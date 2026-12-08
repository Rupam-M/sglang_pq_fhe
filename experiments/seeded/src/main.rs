use serde_json::{json, Value};
use std::time::Instant;
use tfhe::core_crypto::prelude::*;

// Dimension and noise of the flattened GLWE key in TFHE-rs's v1.1
// 2-message-bit, 2-carry-bit, group-3 TUniform parameter set.
const DIM: usize = 2048;
const ROWS: usize = 16;

fn weight_bits(row: usize, column: usize) -> u64 {
    // Finite binary16 weights with varying signs and mantissas.
    ((row as u64 % 2) << 15) | 0x3800 | ((row * 37 + column * 113) % 1024) as u64
}

fn trial(tokens: usize, width: usize, ids_only: bool) -> Value {
    let mut seed_source = new_seeder();
    let seeder = seed_source.as_mut();
    let start = Instant::now();
    let mut generator = SecretRandomGenerator::<DefaultRandomGenerator>::new(seeder.seed());
    let key = allocate_and_generate_new_binary_lwe_secret_key(LweDimension(DIM), &mut generator);
    let key_ms = start.elapsed().as_secs_f64() * 1e3;
    let modulus = CiphertextModulus::new_native();
    let mut samples = Vec::new();
    for i in 0..6 {
        let vocab = if ids_only { 262144 } else { ROWS };
        let ids: Vec<_> = (0..tokens).map(|t| (vocab - 1 + t + i) % vocab).collect();
        let start = Instant::now();
        let mut messages = Vec::new();
        for &id in &ids {
            if ids_only {
                messages.push((id as u64) << 44);
            } else {
                messages.extend((0..ROWS).map(|r| u64::from(r == id) << 44));
            }
        }
        let mut ct = SeededLweCiphertextList::new(0u64, LweDimension(DIM).to_lwe_size(),
            LweCiphertextCount(messages.len()), seeder.seed().into(), modulus);
        encrypt_seeded_lwe_ciphertext_list(&key, &mut ct, &PlaintextList::from_container(messages),
            DynamicDistribution::new_t_uniform(17), seeder);
        let body = bincode::serialize(&ct).unwrap();
        let server = Instant::now();
        let received: SeededLweCiphertextListOwned<u64> = bincode::deserialize(&body).unwrap();
        let expanded = received.decompress_into_lwe_ciphertext_list();
        let mut result_bytes = 0;
        let mut evaluate_ms = 0.0;
        if ids_only {
            for (value, expected) in expanded.iter().zip(&ids) {
                let decoded = decrypt_lwe_ciphertext(&key, &value).0.wrapping_add(1 << 43) >> 44;
                assert_eq!(decoded as usize, *expected);
            }
        } else {
            let mut out = vec![0u64; width * (DIM + 1)];
            // Keep the output on the evaluator. Decryption below is a test oracle.
            for (t, &id) in ids.iter().enumerate() {
                out.fill(0);
                let before = Instant::now();
                for (r, selector) in expanded.iter().skip(t * ROWS).take(ROWS).enumerate() {
                    for (c, dst) in out.chunks_exact_mut(DIM + 1).enumerate() {
                        let w = weight_bits(r, c);
                        for (x, &a) in dst.iter_mut().zip(selector.as_ref()) {
                            *x = x.wrapping_add(a.wrapping_mul(w));
                        }
                    }
                }
                evaluate_ms += before.elapsed().as_secs_f64() * 1e3;
                for (c, dst) in out.chunks_exact(DIM + 1).enumerate() {
                    let ct = LweCiphertext::from_container(dst, modulus);
                    let value = decrypt_lwe_ciphertext(&key, &ct).0.wrapping_add(1 << 43) >> 44;
                    assert_eq!(value, weight_bits(id, c));
                }
                result_bytes += out.len() * 8;
            }
        }
        samples.push(json!({"client_ms": (server - start).as_secs_f64()*1e3,
            "total_local_ms":start.elapsed().as_secs_f64()*1e3, "linear_sum_ms":evaluate_ms,
            "body_bytes":body.len(), "output_coefficient_bytes":result_bytes}));
    }
    json!({"tokens":tokens,"width":width,"ids_only":ids_only,"client_keygen_ms":key_ms,
        "samples_including_warmup":samples})
}

fn main() {
    let results = [trial(1,0,true), trial(16,0,true), trial(1,4096,false), trial(16,64,false)];
    println!("{}", serde_json::to_string(&results).unwrap());
}
