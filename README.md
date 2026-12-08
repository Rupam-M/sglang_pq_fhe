# sglang_pq_fhe

An experimental project to integrate fully homomorphic encryption (FHE) with SGLang using OpenFHE and custom GPU kernels. The goal is for clients to retain their decryption keys while a server evaluates a model with visible weights on encrypted inputs. The server can observe request timing and input length.

The project is in the research stage. Matching plaintext SGLang latency and throughput is a performance target. The first planned benchmark platform is a single NVIDIA RTX PRO 6000 on Modal.

Original project code is licensed under [Apache-2.0](LICENSE).

## Private embedding lookup experiment

The client encrypts a selector for each vocabulary row. The server multiplies each public embedding by its encrypted selector and sums the products in a fixed order. The result stays encrypted until the benchmark client checks it. This reference scans the entire table and sends one ciphertext per row per input token. Its purpose is to measure correctness and expose scaling costs.

The lookup takes ciphertexts and a rectangular table of packed rows. It uses no tokenizer, model checkpoint, serving framework, or GPU API. The first implementation uses OpenFHE CKKS on CPU, with each row fitting into one ciphertext. The separate Modal runner measures a plaintext gather on an RTX PRO 6000 alongside the CPU experiment.

Run from the repository root with a configured Modal CLI:

```sh
cd experiments
MODAL_PROFILE=ai-team-core modal run modal_lookup.py
```

On a system with compatible OpenFHE Python bindings, run the same encrypted experiment directly:

```sh
python experiments/embedding_lookup.py --rows 16 --width 32 --trials 5
```

The runner checks decrypted coordinates against synthetic floating-point embeddings (absolute tolerance 1e-6). Timings exclude session setup, table preparation, serialization, and network transport. GPU event timings cover only the plaintext gather. Full-model accuracy, the 15 ms added end-to-end latency budget, and support on each accelerator require separate tests.

The second reference packs multiple selector rows into each ciphertext. It pads the row stride to a power of two, multiplies by the packed public weights, and rotates and adds to sum the rows. Larger tables use multiple ciphertext blocks. The first embedding-width slots contain the result. The Modal runner tests both methods. Run the packed method on its own with `python experiments/packed_lookup.py --rows 129 --width 63`. Its synthetic table contains binary16 values, and it requires every recovered coordinate to round back to its original binary16 value.

### First CPU measurements

Five warm trials per shape on a Modal CPU container, using one OpenMP thread. Times include query creation, evaluation and decryption in the same process. The extra CPU-only runner is available with `modal run modal_lookup.py --cpu-only` from the experiments directory.

| Vocabulary rows × embedding width | One ciphertext per row, median | Packed lookup, median | Packed ciphertexts per token |
| --- | ---: | ---: | ---: |
| 8 × 16 | 83.7 ms | 29.1 ms | 1 |
| 32 × 64 | 298.3 ms | 35.0 ms | 1 |
| 129 × 63 | unmeasured | 48.9 ms | 2 |

The packed runs recovered every tested coordinate after rounding to binary16. The largest absolute error before rounding was 8.3e-11 or less. These are synthetic lookup measurements. Model generation and transport are outside the timed region. [Modal CPU run](https://modal.com/apps/ai-team-core/main/ap-4MRbdHOdgFsW634oT9Bq7X)

A second run measured OpenFHE binary serialization (excluding session keys). With 16 vocabulary entries and 4,096 coordinates, the query used 8 ciphertexts totaling 6,299,384 bytes. The median in-process lookup took 102.1 ms, including 16.3 ms for server evaluation. All tested coordinates matched after rounding to binary16. On an ideal 1 Gbit/s uplink, the query alone takes at least 50.4 ms to transfer. This packed reference duplicates each selector across embedding coordinates, making query size sensitive to embedding width. [Modal payload measurement](https://modal.com/apps/ai-team-core/main/ap-QuU2H8QXoEk6b6pEmCFPLs)
