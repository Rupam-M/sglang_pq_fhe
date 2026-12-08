//! Private lookup of precomputed first-layer Q vectors at real vocabulary size.
use serde_json::json;
use std::{env, fs, time::Instant};
use tfhe::core_crypto::prelude::*;

const ROWS: usize = 49152;
const WIDTH: usize = 576;
const ADDRESS: usize = 65536;
const N: PolynomialSize = PolynomialSize(2048);
const SMALL: LweDimension = LweDimension(769);

fn ms(start: Instant) -> f64 { start.elapsed().as_secs_f64() * 1000.0 }

fn main() {
    let file = fs::read(env::args().nth(1).expect("public BF16 table path")).unwrap();
    assert_eq!(file.len(), ROWS * WIDTH * 2);
    let width: usize = env::args().nth(2).unwrap_or("4".into()).parse().unwrap();
    assert!((1..=WIDTH).contains(&width));
    let table: Vec<_> = file.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
    let prep = Instant::now();
    // Each independent 4-bit output is a function of the entire private 16-bit ID.
    let outputs = width * 4;
    let mut data = vec![0u64; ADDRESS * outputs];
    for c in 0..width {
        for nibble in 0..4 {
            let block = &mut data[(c * 4 + nibble) * ADDRESS..][..ROWS];
            for (id, value) in block.iter_mut().enumerate() {
                *value = u64::from((table[id * WIDTH + c] >> (4 * nibble)) & 15) << 60;
            }
        }
    }
    let lut = PolynomialList::from_container(data, N);
    let prep_ms = ms(prep);
    let setup = Instant::now();
    // TFHE-rs 1.4.3 LEGACY_WOPBS_PARAM_MESSAGE_2_CARRY_2_KS_PBS.
    let mut seed = new_seeder();
    let seed = seed.as_mut();
    let mut secrets = SecretRandomGenerator::<DefaultRandomGenerator>::new(seed.seed());
    let mut enc = EncryptionRandomGenerator::<DefaultRandomGenerator>::new(seed.seed(), seed);
    let modulus = CiphertextModulus::new_native();
    let glwe = allocate_and_generate_new_binary_glwe_secret_key(GlweDimension(1), N, &mut secrets);
    let big = glwe.clone().into_lwe_secret_key();
    let small = allocate_and_generate_new_binary_lwe_secret_key(SMALL, &mut secrets);
    let big_noise = Gaussian::from_dispersion_parameter(StandardDev(2.9403601535432533e-16), 0.0);
    let small_noise = Gaussian::from_dispersion_parameter(StandardDev(4.3131554647504185e-6), 0.0);
    let standard = par_allocate_and_generate_new_lwe_bootstrap_key(
        &small, &glwe, DecompositionBaseLog(15), DecompositionLevelCount(2), big_noise, modulus, &mut enc);
    let mut fourier = FourierLweBootstrapKeyOwned::new(SMALL, glwe.glwe_dimension().to_glwe_size(),
        N, standard.decomposition_base_log(), standard.decomposition_level_count());
    let ksk = allocate_and_generate_new_lwe_keyswitch_key(&big, &small, DecompositionBaseLog(6),
        DecompositionLevelCount(2), small_noise, modulus, &mut enc);
    let pfks = par_allocate_and_generate_new_circuit_bootstrap_lwe_pfpksk_list(&big, &glwe,
        DecompositionBaseLog(15), DecompositionLevelCount(2), big_noise, modulus, &mut enc);
    let key_bytes = bincode::serialized_size(&standard).unwrap() + bincode::serialized_size(&pfks).unwrap();
    convert_standard_lwe_bootstrap_key_to_fourier(&standard, &mut fourier);
    let ksk_bytes = bincode::serialized_size(&ksk).unwrap();
    drop(standard);
    let setup_ms = ms(setup);
    let fft = Fft::new(N);
    let fft = fft.as_view();
    let mut scratch = ComputationBuffers::new();
    let levels = DecompositionLevelCount(3);
    let vp_bytes = circuit_bootstrap_boolean_vertical_packing_lwe_ciphertext_list_mem_optimized_requirement::<u64>(
        LweCiphertextCount(16), LweCiphertextCount(outputs), SMALL.to_lwe_size(), lut.polynomial_count(),
        big.lwe_dimension().to_lwe_size(), glwe.glwe_dimension().to_glwe_size(), N, levels, fft)
        .unwrap().unaligned_bytes_required();
    let extract_bytes = extract_bits_from_lwe_ciphertext_mem_optimized_requirement::<u64>(
        big.lwe_dimension(), SMALL, glwe.glwe_dimension().to_glwe_size(), N, fft).unwrap().unaligned_bytes_required();
    scratch.resize(vp_bytes.max(extract_bytes));
    let mut samples = Vec::new();
    // Full width uses the validated four-nibble path. Narrow trials compare encodings.
    let selected: Vec<usize> = match env::args().nth(3) {
        Some(mode) => vec![mode.parse().expect("bits per ciphertext")],
        None if width == WIDTH => vec![4],
        None => vec![1, 4, 16],
    };
    let modes = selected.as_slice();
    for &bits in modes {
        assert!([1, 4, 16].contains(&bits));
        for id in [0usize, 12345, ROWS - 1] {
            let start = Instant::now();
            let client_key = if bits == 1 { &small } else { &big };
            let groups = 16 / bits;
            let messages: Vec<u64> = (0..groups).rev().map(|k|
                (((id >> (k * bits)) & ((1 << bits) - 1)) as u64) << (64 - bits)).collect();
            let mut encrypted = SeededLweCiphertextList::new(0u64, client_key.lwe_dimension().to_lwe_size(),
                LweCiphertextCount(groups), seed.seed().into(), modulus);
            encrypt_seeded_lwe_ciphertext_list(client_key, &mut encrypted, &PlaintextList::from_container(messages),
                if bits == 1 {small_noise} else {big_noise}, seed);
            let wire = bincode::serialize(&encrypted).unwrap();
            let server = Instant::now();
            let received: SeededLweCiphertextListOwned<u64> = bincode::deserialize(&wire).unwrap();
            let expanded = received.decompress_into_lwe_ciphertext_list();
            let address = if bits == 1 { expanded } else {
                let mut dest = LweCiphertextList::new(0u64, SMALL.to_lwe_size(), LweCiphertextCount(16), modulus);
                for (input, mut out) in expanded.iter().zip(dest.chunks_exact_mut(bits)) {
                    extract_bits_from_lwe_ciphertext_mem_optimized(&input, &mut out, &fourier, &ksk,
                        DeltaLog(64 - bits), ExtractedBitsCount(bits), fft, scratch.stack());
                }
                dest
            };
            let unpack_ms = ms(server);
            let mut out = LweCiphertextList::new(0u64, big.lwe_dimension().to_lwe_size(), LweCiphertextCount(outputs), modulus);
            circuit_bootstrap_boolean_vertical_packing_lwe_ciphertext_list_mem_optimized(&address, &mut out,
                &lut, &fourier, &pfks, DecompositionBaseLog(5), levels, fft, scratch.stack());
            let server_ms = ms(server);
            let mut words = vec![0u16; width];
            for (i, ct) in out.iter().enumerate() {
                let value = decrypt_lwe_ciphertext(&big, &ct).0.wrapping_add(1 << 59) >> 60;
                words[i/4] |= (value as u16) << (4 * (i % 4));
            }
            let mismatches = words.iter().zip(&table[id*WIDTH..]).filter(|(a,b)| a != b).count();
            samples.push(json!({"id":id,"bits_per_ciphertext":bits,"binary_request_bytes":wire.len(),
                "id_expand_ms":unpack_ms,"server_ms":server_ms,"local_ms":ms(start),"mismatches":mismatches,
                "first_four_bf16":&words[..words.len().min(4)]}));
            eprintln!("width={width} bits={bits} id={id} mismatches={mismatches}");
        }
    }
    println!("{}",json!({"rows":ROWS,"width":width,"lut_prep_ms":prep_ms,"setup_ms":setup_ms,
        "bootstrap_and_packing_key_bytes":key_bytes,"keyswitch_key_bytes":ksk_bytes,
        "lookup_table_bytes":lut.as_ref().len()*8,"samples":samples}));
}
