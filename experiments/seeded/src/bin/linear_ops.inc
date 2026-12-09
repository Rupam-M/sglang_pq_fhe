// Seeded additive LWE selectors for a tiled accelerator-side encrypted dot product.
const TILE: usize = 512;

fn linear_key(directory: &Path) -> io::Result<()> {
    let mut source = new_seeder();
    let mut rng = SecretRandomGenerator::<DefaultRandomGenerator>::new(source.seed());
    let key = allocate_and_generate_new_binary_lwe_secret_key(LweDimension(2048), &mut rng);
    write_words(&mut fs::File::create_new(directory.join("secret.bin"))?, key.as_ref())
}

fn linear_encrypt(path: &Path, rows: usize) -> io::Result<()> {
    let key = LweSecretKey::from_container(read_words(&mut fs::File::open(path)?, 2048)?);
    let index: usize = serde_json::from_reader(io::stdin())?;
    assert!(index < rows);
    let mut seeder = new_seeder();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for first in (0..rows).step_by(TILE) {
        let count = TILE.min(rows-first);
        let mut plain = vec![0u64; count];
        if (first..first+count).contains(&index) {
            plain[index-first] = 1u64 << 60;
        }
        let mut packed = SeededLweCiphertextList::new(0u64, LweSize(2049), LweCiphertextCount(count),
            seeder.seed().into(), CiphertextModulus::new_native());
        encrypt_seeded_lwe_ciphertext_list(&key, &mut packed, &PlaintextList::from_container(plain),
            Gaussian::from_dispersion_parameter(StandardDev(2.9403601535432533e-16), 0.0), seeder.as_mut());
        stdout.write_all(&packed.compression_seed().seed.0.to_le_bytes())?;
        write_words(&mut stdout, packed.as_ref())?;
    }
    stdout.flush()
}

fn linear_expand(rows: usize) -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    for first in (0..rows).step_by(TILE) {
        let count = TILE.min(rows-first);
        let mut seed = [0u8; 16];
        input.read_exact(&mut seed)?;
        let packed = SeededLweCiphertextList::from_container(read_words(&mut input, count)?, LweSize(2049),
            CompressionSeed{seed: Seed(u128::from_le_bytes(seed))}, CiphertextModulus::new_native());
        write_words(&mut output, packed.decompress_into_lwe_ciphertext_list().as_ref())?;
    }
    output.flush()
}
