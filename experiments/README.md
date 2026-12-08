# Experiment log

We are testing whether encrypted inference can preserve model outputs and stay within 15 ms of plaintext SGLang per warm request. The first measurements cover one embedding lookup in a single process. End-to-end generation, greedy token agreement, and accelerator compatibility still need measurement.

| Date | Experiment | Status | Finding |
| --- | --- | --- | --- |
| 2026-12-07 | [Private row selection and packing](#private-row-selection-and-packing) | Completed on CPU | Packing reduced the 32-row query from 32 ciphertexts to one. |
| 2026-12-07 | [Embedding width and request size](#embedding-width-and-request-size) | Completed on CPU | At width 4,096, a single-token request used 6.30 MB for a 16-row table. |
| 2026-12-07 | [Plaintext GPU baseline](#plaintext-gpu-baseline) | Canceled before allocation | Both RTX PRO 6000 requests ended without GPU timings. |

## Private row selection and packing

Can a server select a public embedding without receiving the private row index, and how much does packing help? The client encrypts a selector that picks one row. The server scans the table in a fixed order. The reference sends one ciphertext per row. The packed implementation places several selectors in one ciphertext, then rotates and adds the products to recover the selected embedding. [Per-row implementation](embedding_lookup.py) · [Packed implementation](packed_lookup.py)

| Table rows × width | Per-row lookup, median | Packed lookup, median | Packed ciphertexts per token |
| --- | ---: | ---: | ---: |
| 8 × 16 | 83.7 ms | 29.1 ms | 1 |
| 32 × 64 | 298.3 ms | 35.0 ms | 1 |
| 129 × 63 | Unmeasured | 48.9 ms | 2 |

The per-row reference passed its absolute error threshold of 1e-6. The packed implementation recovered every tested coordinate after rounding to binary16 (FP16), including on the uneven 129 × 63 table that spans two ciphertext blocks. Maximum observed packed error before rounding was 8.23e-11. [First CPU run](https://modal.com/apps/ai-team-core/main/ap-4MRbdHOdgFsW634oT9Bq7X)

## Embedding width and request size

The packed design repeats each private selector across the width of its embedding. How does that affect the number of bytes a client must upload? This follow-up measured OpenFHE binary serialization and timed the server evaluation separately.

| Table rows × width | Query ciphertexts | Query bytes | Response bytes | Median CPU evaluation | Median in-process lookup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 × 16 | 1 | 787,423 | 525,453 | 10.2 ms | 29.0 ms |
| 32 × 64 | 1 | 787,423 | 525,453 | 15.1 ms | 34.4 ms |
| 129 × 63 | 2 | 1,574,846 | 525,453 | 23.2 ms | 52.7 ms |
| 16 × 4,096 | 8 | 6,299,384 | 525,453 | 16.3 ms | 102.1 ms |

All sampled packed outputs again matched after FP16 rounding. At an assumed 1 Gbit/s, uploading 6,299,384 bytes takes at least 50.4 ms even before network overhead. That is a calculated transfer time. The benchmark measured serialized size and in-process computation. **Next question:** Can we encode the row choice independently of embedding width, and how much extra server computation would that require? [Payload measurement run](https://modal.com/apps/ai-team-core/main/ap-QuU2H8QXoEk6b6pEmCFPLs)

## Plaintext GPU baseline

The Modal runner requests one NVIDIA RTX PRO 6000 to time a plaintext row gather with CUDA events. OpenFHE lookup runs on CPU in this runner. The first GPU request was superseded, and the combined run was canceled after it remained unallocated. GPU baseline timing and encrypted GPU execution remain open. [First GPU request](https://modal.com/apps/ai-team-core/main/ap-LtYStCWpCaGCBS5hpoDjt1) · [Combined GPU request](https://modal.com/apps/ai-team-core/main/ap-NNcMajixJ0N7FqucKLtHcq)

## Reproduce the measurements

The CPU runs used a two-CPU Modal reservation, one OpenMP thread, OpenFHE Python 1.6.1.1.24.4, and CKKS with multiplicative depth 1 and a 50-bit scaling modulus. Each shape used deterministic synthetic weights, one warm-up and five timed lookups cycling through the first, last, and middle rows. Both client and server operations ran in one process. The lookup timer covers query construction, evaluation, and decryption. Setup, table preparation, serialization, and network transfer are outside that timer. The fixtures use no model checkpoint or tokenizer. [Benchmark source revision](https://github.com/Rupam-M/sglang_pq_fhe/tree/13538df/experiments)

From the repository root, with a configured Modal CLI, run the current CPU suite. To request the plaintext GPU baseline as well, omit `--cpu-only`. [Modal runner](modal_lookup.py)

```sh
cd experiments
MODAL_PROFILE=ai-team-core modal run modal_lookup.py --cpu-only
```

For a single shape, use compatible OpenFHE Python bindings and run from the repository root.

```sh
python experiments/embedding_lookup.py --rows 32 --width 64 --trials 5
python experiments/packed_lookup.py --rows 16 --width 4096 --trials 5
```

## Recording future experiments

Add a dated index row and a section for each new question. Record the source revision, run link, command, hardware, model or synthetic input, baseline, trial count, and what the timer includes. Report accuracy alongside latency and payload size where relevant. For retries, keep the earlier result and link the new run. For blocked or canceled runs, record where execution stopped so the next contributor can resume.
