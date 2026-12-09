//! Fixed v1 binary formats for separate client and evaluation processes.
use std::{env, fs, io::{self, Read, Write}, path::Path};
use tfhe::core_crypto::{commons::math::random::{CompressionSeed, Seed}, prelude::*};

const N: PolynomialSize = PolynomialSize(2048);
const SMALL: LweDimension = LweDimension(769);
const G: GlweSize = GlweSize(2);
const ROWS: usize = 49152;

const WORDS: usize = 3;
const BSK: usize = 769 * 2 * 4 * 2048;
const PFKS: usize = 2 * 2049 * 2 * 2 * 2048;
const KSK: usize = 2048 * 2 * 770;

fn write_words(file: &mut impl Write, words: &[u64]) -> io::Result<()> {
    for chunk in words.chunks(8192) {
        let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.write_all(&bytes)?;
    }
    Ok(())
}

fn read_words(file: &mut impl Read, count: usize) -> io::Result<Vec<u64>> {
    let mut data = Vec::with_capacity(count);
    let mut buf = [0u8; 65536];
    while data.len() < count {
        let size = ((count - data.len()) * 8).min(buf.len());
        file.read_exact(&mut buf[..size])?;
        data.extend(buf[..size].chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())));
    }
    Ok(data)
}

fn setup(dir: &Path) -> io::Result<()> {
    let mut seed = new_seeder();
    let seed = seed.as_mut();
    let mut secrets = SecretRandomGenerator::<DefaultRandomGenerator>::new(seed.seed());
    let mut enc = EncryptionRandomGenerator::<DefaultRandomGenerator>::new(seed.seed(), seed);
    let modulus = CiphertextModulus::new_native();
    let glwe = allocate_and_generate_new_binary_glwe_secret_key(G.to_glwe_dimension(), N, &mut secrets);
    let big = glwe.clone().into_lwe_secret_key();
    let small = allocate_and_generate_new_binary_lwe_secret_key(SMALL, &mut secrets);
    let noise = Gaussian::from_dispersion_parameter(StandardDev(2.9403601535432533e-16), 0.0);
    let noise_small = Gaussian::from_dispersion_parameter(StandardDev(4.3131554647504185e-6), 0.0);
    let standard = par_allocate_and_generate_new_lwe_bootstrap_key(&small, &glwe,
        DecompositionBaseLog(15), DecompositionLevelCount(2), noise, modulus, &mut enc);
    let pf = par_allocate_and_generate_new_circuit_bootstrap_lwe_pfpksk_list(&big, &glwe,
        DecompositionBaseLog(15), DecompositionLevelCount(2), noise, modulus, &mut enc);
    let ks = allocate_and_generate_new_lwe_keyswitch_key(&big, &small, DecompositionBaseLog(6),
        DecompositionLevelCount(2), noise_small, modulus, &mut enc);
    let mut public = fs::File::create_new(dir.join("evaluation.bin"))?;
    assert_eq!((standard.as_ref().len(), pf.as_ref().len(), ks.as_ref().len()), (BSK, PFKS, KSK));
    write_words(&mut public, standard.as_ref())?;
    write_words(&mut public, pf.as_ref())?;
    write_words(&mut public, ks.as_ref())?;
    write_words(&mut fs::File::create_new(dir.join("secret.bin"))?, big.as_ref())
}

// Created on the client. The evaluator receives only the resulting switching key.
fn bridge_key(dir: &Path, dimension: usize) -> io::Result<()> {
    assert!((1..=4096).contains(&dimension));
    let source = LweSecretKey::from_container(read_words(&mut io::stdin().lock(), dimension)?);
    let target = LweSecretKey::from_container(read_words(&mut fs::File::open(dir.join("secret.bin"))?, 2048)?);
    let mut seed = new_seeder();
    let seed = seed.as_mut();
    let mut enc = EncryptionRandomGenerator::<DefaultRandomGenerator>::new(seed.seed(), seed);
    let key = allocate_and_generate_new_lwe_keyswitch_key(&source, &target,
        DecompositionBaseLog(4), DecompositionLevelCount(10),
        Gaussian::from_dispersion_parameter(StandardDev(2.9403601535432533e-16), 0.0),
        CiphertextModulus::new_native(), &mut enc);
    write_words(&mut fs::File::create_new(dir.join("bridge.bin"))?, key.as_ref())
}

fn model_geometry(arg: &str) -> (usize, usize) {
    let rows: usize = arg.parse().expect("expected a vocabulary size");
    assert!((1..=1 << 20).contains(&rows));
    let bits = rows.next_power_of_two().trailing_zeros().max(11) as usize;
    (bits, rows)
}

fn serve(keys: &Path, table: &Path, bits: usize, rows: usize, bridge: Option<&Path>, bit_output: bool, model: bool) -> io::Result<()> {
    let modulus = CiphertextModulus::new_native();
    let mut file = fs::File::open(keys)?;
    assert_eq!(file.metadata()?.len(), ((BSK+PFKS+KSK)*8) as u64);
    let std_key = LweBootstrapKey::from_container(read_words(&mut file, BSK)?, G, N,
        DecompositionBaseLog(15), DecompositionLevelCount(2), modulus);
    let mut fourier = FourierLweBootstrapKeyOwned::new(SMALL, G, N, DecompositionBaseLog(15), DecompositionLevelCount(2));
    convert_standard_lwe_bootstrap_key_to_fourier(&std_key, &mut fourier);
    drop(std_key);
    let pf = LwePrivateFunctionalPackingKeyswitchKeyList::from_container(read_words(&mut file, PFKS)?,
        DecompositionBaseLog(15), DecompositionLevelCount(2), LweSize(2049), G, N, modulus);
    let ks = LweKeyswitchKey::from_container(read_words(&mut file, KSK)?,
        DecompositionBaseLog(6), DecompositionLevelCount(2), SMALL.to_lwe_size(), modulus);
    let bridge = if let Some(path) = bridge {
        let mut f = fs::File::open(path)?;
        let bytes = f.metadata()?.len() as usize;
        assert!(bytes % (2049 * 10 * 8) == 0 && (1..=4096).contains(&(bytes / (2049 * 10 * 8))));
        Some(LweKeyswitchKey::from_container(read_words(&mut f, bytes/8)?,
            DecompositionBaseLog(4), DecompositionLevelCount(10), LweSize(2049), modulus))
    } else { None };
    let domain = 1usize << bits;
    let bytes = fs::read(table)?;
    let stride = if model { 4 } else { 2 };
    assert_eq!(bytes.len(), rows * WORDS * stride);
    let chunk_bits = if bit_output { 1 } else { 4 };
    let chunks = if model { bits.div_ceil(4) } else { 16 / chunk_bits };
    let output_count = WORDS * chunks;
    let shift = if bit_output { 62 } else { 60 };
    let mut values = vec![0u64; domain * output_count];
    for (i, b) in bytes.chunks_exact(stride).enumerate() {
        let word = if model { u32::from_le_bytes(b.try_into().unwrap()) } else { u16::from_le_bytes(b.try_into().unwrap()) as u32 };
        assert!(!model || word < rows as u32);
        for n in 0..chunks {
            let digit = (word >> (chunk_bits * n)) & ((1 << chunk_bits) - 1);
            values[((i % WORDS) * chunks + n) * domain + i / WORDS] = u64::from(digit) << shift;
        }
    }
    let lut = PolynomialList::from_container(values, N);
    let fft = Fft::new(N);
    let fft = fft.as_view();
    let levels = DecompositionLevelCount(3);
    let mut scratch = ComputationBuffers::new();
    let extract = extract_bits_from_lwe_ciphertext_mem_optimized_requirement::<u64>(
        LweDimension(2048), SMALL, G, N, fft).unwrap().unaligned_bytes_required();
    let pack = circuit_bootstrap_boolean_vertical_packing_lwe_ciphertext_list_mem_optimized_requirement::<u64>(
        LweCiphertextCount(bits), LweCiphertextCount(output_count), SMALL.to_lwe_size(), lut.polynomial_count(),
        LweSize(2049), G, N, levels, fft).unwrap().unaligned_bytes_required();
    scratch.resize(extract.max(pack));
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    stdout.write_all(b"READY\n")?;
    stdout.flush()?;
    let mut request = vec![0u8; bridge.as_ref().map_or(24, |key| key.input_key_lwe_dimension().to_lwe_size().0 * 8)];
    while stdin.read_exact(&mut request).is_ok() {
        let input = if let Some(key) = &bridge {
            let source = LweCiphertext::from_container(read_words(&mut &request[..], request.len() / 8)?, modulus);
            let mut switched = LweCiphertext::new(0u64, LweSize(2049), modulus);
            keyswitch_lwe_ciphertext(key, &source, &mut switched);
            switched
        } else {
            let seed = Seed(u128::from_le_bytes(request[..16].try_into().unwrap()));
            let body = u64::from_le_bytes(request[16..].try_into().unwrap());
            let compact = SeededLweCiphertextList::from_container(vec![body], LweSize(2049), CompressionSeed{seed}, modulus);
            LweCiphertext::from_container(compact.decompress_into_lwe_ciphertext_list().into_container(), modulus)
        };
        let mut address = LweCiphertextList::new(0u64, SMALL.to_lwe_size(), LweCiphertextCount(bits), modulus);
        extract_bits_from_lwe_ciphertext_mem_optimized(&input, &mut address, &fourier, &ks,
            DeltaLog(64 - bits), ExtractedBitsCount(bits), fft, scratch.stack());
        let mut out = LweCiphertextList::new(0u64, LweSize(2049), LweCiphertextCount(output_count), modulus);
        circuit_bootstrap_boolean_vertical_packing_lwe_ciphertext_list_mem_optimized(
            &address, &mut out, &lut, &fourier, &pf, DecompositionBaseLog(5), levels, fft, scratch.stack());
        write_words(&mut stdout, out.as_ref())?;
        stdout.flush()?;
    }
    Ok(())
}

include!("linear_ops.inc");

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().collect();
    match args[1].as_str() {
        "linear-key" => linear_key(Path::new(&args[2])),
        "linear-encrypt" => linear_encrypt(Path::new(&args[2]), model_geometry(&args[3]).1),
        "linear-expand" => linear_expand(model_geometry(&args[2]).1),
        "setup" => setup(Path::new(&args[2])),
        "serve" => serve(Path::new(&args[2]), Path::new(&args[3]), 16, ROWS, None, false, false),
        "serve-model" => {
            let (bits, rows) = model_geometry(&args[4]);
            serve(Path::new(&args[2]), Path::new(&args[3]), bits, rows, None, false, true)
        }
        "serve-score" => serve(Path::new(&args[2]), Path::new(&args[3]), 20, 1 << 20, None, false, false),
        "bridge-key" => bridge_key(Path::new(&args[2]), args[3].parse().unwrap()),
        mode @ ("serve-bridge" | "serve-bridge-bits") => serve(Path::new(&args[2]), Path::new(&args[3]), 20, 1 << 20, Some(Path::new(&args[4])), mode == "serve-bridge-bits", false),
        command @ ("encrypt" | "encrypt-score" | "encrypt-model" | "decrypt-model" | "decrypt") => {
            let mut f = fs::File::open(&args[2])?;
            let key = LweSecretKey::from_container(read_words(&mut f, 2048)?);
            let modulus = CiphertextModulus::new_native();
            if command.starts_with("encrypt") {
                let (bits, limit) = if command == "encrypt-model" { model_geometry(&args[3]) } else if command == "encrypt-score" { (20, 1 << 20) } else { (16, ROWS) };
                let id: u64 = serde_json::from_reader(io::stdin())?;
                assert!(id < limit as u64);
                let mut seed = new_seeder();
                let seed = seed.as_mut();
                let mut ct = SeededLweCiphertextList::new(0u64, LweSize(2049), LweCiphertextCount(1), seed.seed().into(), modulus);
                encrypt_seeded_lwe_ciphertext_list(&key, &mut ct, &PlaintextList::from_container(vec![id << (64 - bits)]),
                    Gaussian::from_dispersion_parameter(StandardDev(2.9403601535432533e-16), 0.0), seed);
                io::stdout().write_all(&ct.compression_seed().seed.0.to_le_bytes())?;
                write_words(&mut io::stdout(), ct.as_ref())
            } else {
                let chunks = if command == "decrypt-model" { model_geometry(&args[3]).0.div_ceil(4) } else { 4 };
                let data = read_words(&mut io::stdin(), 2049 * WORDS * chunks)?;
                let mut words = [0u32; WORDS];
                for (i, chunk) in data.chunks_exact(2049).enumerate() {
                    let ct = LweCiphertext::from_container(chunk, modulus);
                    let v = decrypt_lwe_ciphertext(&key, &ct).0.wrapping_add(1 << 59) >> 60;
                    words[i/chunks] |= (v as u32) << (4*(i%chunks));
                }
                println!("{}",serde_json::to_string(&words)?);
                Ok(())
            }
        }
        _ => panic!("expected setup, encrypt, serve, or decrypt")
    }
}
