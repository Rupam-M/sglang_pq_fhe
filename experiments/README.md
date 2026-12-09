# Experiment log

We are testing whether encrypted inference can preserve model outputs and stay within 15 ms of plaintext SGLang per warm request. The first measurements cover one embedding lookup in a single process. The [portable encrypted lookup](#portable-encrypted-lookup) now has end-to-end checks on real devices. Online generation through the full encrypted transformer remains open.

| Date | Experiment | Status | Finding |
| --- | --- | --- | --- |
| 2026-12-07 | [Private row selection and packing](#private-row-selection-and-packing) | Completed on CPU | Packing reduced the 32-row query from 32 ciphertexts to one. |
| 2026-12-07 | [Embedding width and request size](#embedding-width-and-request-size) | Completed on CPU | At width 4,096, a single-token request used 6.30 MB for a 16-row table. |
| 2026-12-07 | [Plaintext GPU baseline](#plaintext-gpu-baseline) | Canceled before allocation | Both RTX PRO 6000 requests ended without GPU timings. |
| 2026-12-07 | [Compact token requests](#compact-token-requests) | Completed on CPU | A 16-token batch fit in one ciphertext. A separate one-use setup reduced the single-token online body to 17 bytes. |
| 2026-12-07 | [Page load and overlapping selector preparation](#page-load-and-overlapping-selector-preparation) | Completed in Chrome and on Modal CPU | Background preparation reduced median exposed wait from 81 to 4 ms. First-session upload was 78.7 MB. |
| 2026-12-07 | [Rotation keys and request budgets](#rotation-keys-and-request-budgets) | Completed on Modal CPU | Two keys reduced setup to 5.25 MB. The JSON request still exceeded 1 MB. |
| 2026-12-07 | [Seeded encrypted token transport and lookup](#seeded-encrypted-token-transport-and-lookup) | Completed on Modal CPU | One encrypted token ID fit a 155-byte JSON envelope. The separate private row lookup used 315 bytes and took 73 ms on a 16-row table. |
| 2026-12-07 | [First projection at model vocabulary size](#first-projection-at-model-vocabulary-size) | Measured on CPU and RTX PRO 6000 | 64-byte encrypted ID, full 49,152-row vocabulary, and a 576-coordinate Q vector. Session size and latency exceed the target. |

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

## Compact token requests

Can a client send the same number of bytes for narrow and wide embeddings? We repeated the encrypted choice of row across CKKS slots and rearranged the public table into diagonals. The server rotates the choice and multiplies by each diagonal. Several token positions can share a single ciphertext. A five-trial CPU run compared both layouts on identical 16-row FP16 tables at widths 64 and 4,096. It also exercised padding, multiple output ciphertexts, and a separate preprocessing variant. [Implementation](compact_lookup.py) · [Full results](results/compact_lookup.json) · [Modal run](https://modal.com/apps/ai-team-core/main/ap-nq51SRew6KBbmRnbv9BFL0)

| Method | Rows × width | Tokens | Online upload, bytes | Prior upload per use, bytes | Server median, ms | Lookup median, ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Previous packing | 16 × 64 | 1 | 787,423 | 0 | 16.2 | 36.7 |
| Previous packing | 16 × 4096 | 1 | 6,299,384 | 0 | 20.9 | 120.5 |
| Shared selector | 16 × 64 | 1 | 787,423 | 0 | 127.0 | 148.3 |
| Shared selector | 16 × 4096 | 1 | 787,423 | 0 | 127.4 | 148.8 |
| Shared selector | 16 × 64 | 16 | 787,423 | 0 | 125.6 | 146.5 |
| Shared selector | 16 × 4096 | 16 | 787,423 | 0 | 325.4 | 420.8 |
| Shared selector | 13 × 65 | 3 | 787,423 | 0 | 115.9 | 136.9 |
| One-use selector | 16 × 64 | 1 | 17 | 787,439 | 116.0 | 125.1 |
| One-use selector | 16 × 4096 | 1 | 17 | 787,439 | 123.0 | 133.9 |

The shared selector cut single-token upload eightfold at width 4,096. Batching 16 tokens reduced upload to 49,214 bytes per token. The wide batch produced 4,203,624 serialized output bytes, which a future server could retain as encrypted model input. All tested outputs matched after FP16 rounding. Extra rotations increased server evaluation time. Each tested compact configuration used 39,334,963 bytes of rotation keys and 629 bytes of context at setup. Different prompt layouts may require different rotation keys.

For the one-use variant, the client privately chooses a uniform random row and uploads its encrypted selector and a fresh 16-byte handle before it knows the token. At lookup it sends the handle and a one-byte modular offset. The server consumes the handle and shifts the encrypted selector to the intended row. The private random row must be independent for every use. Reuse would expose differences between token IDs. This is a single-process experiment with fresh state per trial. A serving implementation would need session isolation and atomic one-use handling across retries and concurrent workers.

For one token the combined prior and online upload was 787,456 bytes, excluding reusable setup. HTTP, session routing, encryption in transit, and network time are outside these application-body measurements. The one-use lookup timer starts after provisioning. The tested layouts require the padded vocabulary size times the padded token count to fit the ciphertext slot count. A realistic vocabulary needs another layout or partitioning. First-visit readiness, a complete model request, and the 15 ms target remain unverified.

Reproduce in the experiments directory with `MODAL_PROFILE=ai-team-core modal run modal_lookup.py --compact`. The first compact run measured the shared-selector layout before the one-use variant was added. [Initial compact run](https://modal.com/apps/ai-team-core/main/ap-7XKUBmuM6QRuBG9J4LSWPm)

## Page load and overlapping selector preparation

**First visit.** Five fresh Chrome profiles fetched the Gemma 4 E4B tokenizer, its config, and the browser runtime from localhost. Brotli quality 6 reduced the tokenizer from 32,156,872 to 4,588,424 bytes. From the start of the page script through the first encoding of “The capital of France is”, the median was 303 ms. All five runs returned the same six token IDs. An ideal 100 Mbit/s download of the compressed tokenizer alone takes 367 ms. This is a bandwidth estimate, separate from the local browser measurement.

**Session setup.** A single native OpenFHE session used the union of rotation keys for the 16-token prompt layout and the one-token continuation layout. Key generation and serialization took 233 ms in one Modal CPU observation. The serialized context and rotation keys totaled 78,669,432 bytes, equivalent to 6.29 seconds of upload on an ideal 100 Mbit/s uplink. The browser tokenizer and native key setup ran in separate experiments. Browser key generation and a deployed page-to-server session remain unmeasured.

**Continuation timing.** On two Modal CPUs we ran a 16-token synthetic prompt followed by three dependent single-token lookups at embedding width 4,096 with 16 vocabulary entries. A separate native process prepared each fresh selector. Real encryption, serialization, lookup and decryption ran locally, with simulated 100 Mbit/s upload delays for the prompt and prepaid bodies. The serial path began preparing after the preceding lookup completed. The overlapping path began when the preceding query was ready for evaluation. The runner alternated order over five measured pairs after warm-up.

| Median | Serial | Overlapping |
| --- | ---: | ---: |
| Warm-session prompt lookup and verification | 497 ms | 496 ms |
| Exposed wait for one prepared selector, including local import | 81 ms | 4 ms |
| Prompt plus three dependent lookups | 1,085 ms | 851 ms |

The prompt used 787,423 bytes. Each continuation used 787,695 bytes of preparation and a 17-byte online request body. Every checked coordinate matched after FP16 rounding. The benchmark derives each next row from the previous decrypted result to enforce dependency. Timings include local decoding and verification. They exclude model execution, network round-trip latency, result transmission, and cold setup. An application that sends immediately on first visit could still be waiting for session keys.

Reproduce the CPU run from the experiments directory with `MODAL_PROFILE=ai-team-core modal run modal_lookup.py --overlap`. For the browser run, use the E4B config and tokenizer JSON (tokenizer SHA-256 `7b512484de7440c449024ae8686cb8dbab12f2cf59bb53aaa89760cd6d86320a`), compress the tokenizer with `brotli -q 6`, and pass the resulting file and the browser runtime from `@huggingface/tokenizers@0.2.0` to the harness:

```sh
python tokenizer_load.py --chrome /path/to/chrome --runtime /path/to/dist/tokenizers.mjs --config tokenizer_config.json --tokenizer tokenizer.json.br
```

[Raw timings](results/page_load_overlap.json) · [Modal run](https://modal.com/apps/ai-team-core/main/ap-ba2EULX9ii6ZBTTtVImagv) · [Gemma assets](https://huggingface.co/google/gemma-4-E4B/tree/main)

## Rotation keys and request budgets

A fixed synthetic workload used a 16-row, 4,096-coordinate embedding table and prompt lengths of one and 16. The plaintext reference is compact UTF-8 chat-completions JSON with model `lookup-test` and a single user message containing one or 16 copies of “hello”. Its serialized sizes were 70 and 160 bytes. The encrypted JSON carries a model, a session handle, and the base64-encoded ciphertexts. HTTP headers and TLS framing are excluded on both sides. These are request comparisons. Embedding outputs stay at the server in the proposed architecture.

| Rotation strategy | Keys | Cold upload, bytes | Encrypted JSON per request, bytes | Warm lookup for 1 token, ms | Warm lookup for 16 tokens, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct rotations | 30 | 78,669,432 | 1,049,967 | 158.9 | 692.7 |
| Compose powers of two | 8 | 20,979,800 | 1,049,967 | 176.0 | 650.1 |
| Repeated unit shift per layout | 2 | 5,246,264 | 1,049,967 | 170.7 | 689.3 |
| Client supplies rotated encryptions | 0 | 629 | 16,798,512 | 406.5 | 1,013.9 |

The evaluator reuses intermediate rotations. Each of the first three strategies needs 15 rotation operations to produce the same set, with different dependency depths. Every tested FP16 coordinate matched. Medians cover five warm trials on CPU, including base64 and JSON encoding, decoding and client decryption. Cold upload counts context and rotation keys. With two keys, uploading setup alone takes at least 420 ms at an ideal 100 Mbit/s. Changing the key basis helps setup but leaves the ciphertext request size unchanged. The zero-key design shifts rotation work and bytes to the client.

Run from the experiments directory with `MODAL_PROFILE=ai-team-core modal run modal_lookup.py --budget`. [Benchmark](request_budget.py) · [Raw results](results/request_budget.json) · [Modal run](https://modal.com/apps/ai-team-core/main/ap-Nm5ctuBlpC7WA7yMMykEWj)

### Research comparison

Pirouette is directly relevant to an encrypted token ID. Table 7 reports a 36-byte online lookup for a database of 2²⁵ records, 1.2 GB of offline communication, and 14 seconds for its fully parallel run on 32 cores. Its compact fresh encryption motivates the seeded transport experiment below. Reconstructing an encrypted selection from an encrypted index is a separate, expensive operation. [Pirouette, PoPETs 2026](https://petsymposium.org/popets/2026/popets-2026-0045.pdf)

YPIR moves database preparation to the server and eliminates offline client communication. Table 1 reports a 1.5 MB upload and 687 ms server time for a single-bit retrieval from an 8 GB database. InsPIRe reduces key-switching material and reports up to 50% lower online query communication than YPIR. These results concern retrieval on different workloads. A usable inference backend must also consume the encrypted output. [YPIR, USENIX Security 2024](https://www.usenix.org/system/files/usenixsecurity24-menon.pdf) · [InsPIRe, IEEE S&P 2026](https://eprint.iacr.org/2025/1352)

## Seeded encrypted token transport and lookup

TFHE-rs can send a public random seed and the remaining ciphertext coefficients. The server regenerates the omitted random mask from the seed. Each query uses fresh randomness. The client generates a local secret key. These experiments assume public, pre-agreed parameters and require zero per-client evaluation-key or selector uploads. The experiment exercises the seeded encryption idea from Pirouette. It implements two smaller tasks:

* **Token transport** encodes an 18-bit token ID in one LWE plaintext per token, serializes, expands, and checks decryption. The verifier has the secret key. An inference server would still need a way to turn the encrypted ID into a private table selection.
* **Private lookup** sends one encrypted selector for each of 16 vocabulary rows per token. The evaluator scans the public table, multiplies by the integer bit patterns of synthetic FP16 weights, and adds ciphertexts. Local verification decrypts the selected row and checks every bit pattern. The result represents FP16 encodings as encrypted integers. Using them in CKKS transformer arithmetic would require conversion.

| Task | Tokens | Binary body | FHE JSON bytes | Plain chat JSON bytes | Client encode median | Local round trip median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ID transport | 1 | 64 B | 155 | 70 | 0.14 ms | 0.29 ms |
| ID transport | 16 | 184 B | 315 | 160 | 2.21 ms | 4.41 ms |
| Lookup, width 4,096 | 1 | 184 B | 315 | 70 | 2.21 ms | 73.07 ms |
| Lookup, width 64 | 16 | 2,104 B | 2,875 | 160 | 35.24 ms | 82.88 ms |

JSON sizes use the same compact envelope as the rotation experiments. They are derived exactly from the measured binary lengths, base64 encoding and envelope overhead. The plaintext examples have matched synthetic token counts. Timings cover the binary path in native Rust on Modal CPU with five measured trials after warm-up. They include encryption, binary serialization, expansion and correctness checks. Browser startup, JSON parsing, HTTP, TLS, model execution and GPU work are outside the timer. The one-token lookup used 67,141,632 bytes of encrypted intermediate coefficients. Upload size for its one-hot query grows linearly with vocabulary size. The previously tested 17-byte continuation still requires about 788 KB per token paid before Send.

The seed reduces fresh client uploads substantially. These measurements leave a gap between delivering compact encrypted IDs and using them for inference over a realistic vocabulary. Security of a complete protocol, browser timing, cross-scheme conversion, end-to-end parity and the 15 ms added-latency goal remain open.

The prototype uses TFHE-rs 1.4.3 core primitives, a native 64-bit modulus, a binary secret of dimension 2,048, and TUniform noise bound parameter 17. Dimension and noise are taken from the flattened GLWE key parameters in the library's v1.1 group-3, two-message-bit, two-carry-bit set. Run from the experiments directory with `MODAL_PROFILE=ai-team-core modal run seeded_modal.py`. [Rust benchmark](seeded/src/main.rs) · [Full samples](results/seeded_lookup.json) · [Modal run](https://modal.com/apps/ai-team-core/main/ap-3P2I5QP2M6TU6MKHEeUbRx) · [TFHE-rs seeded encryption](https://docs.rs/tfhe/1.4.3/tfhe/core_crypto/algorithms/lwe_encryption/fn.encrypt_seeded_lwe_ciphertext_list.html)

## First projection at model vocabulary size

Can a compact encrypted input produce all 576 values of the first attention query projection for a real checkpoint? We used SmolLM2-135M revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` with 49,152 vocabulary rows and BF16 weights. The target is the first layer's Q vector before rotary position encoding. The public fixtures are token IDs 0, 12,345, and 49,151. No subsequent transformer layers run in the encrypted benchmarks. [Model configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/config.json) · [Recorded samples](results/model_projection.json)

**Plaintext control.** Plain SGLang v0.5.6.post2 on a single NVIDIA RTX PRO 6000 generated one greedy token from one token ID in a median 11.04 ms after the first three warm-up requests (six timed calls). Prefix caching and CUDA graphs were disabled. The isolated eager embedding, normalization, and Q projection took 0.056 ms. Timing was local to the running container. The complete generation timing and the projection timing cover different work. [RTX control run](https://modal.com/apps/ai-team-core/main/ap-S8sPsnxBZ7PlSUyYIB4ph5)

**Private fused lookup.** The first projection depends only on the public model and the token ID, so the server can compute every possible row once. A TFHE-rs CPU evaluator receives the seeded encrypted ID, extracts address bits and uses circuit bootstrapping and vertical packing to privately select the precomputed values. The evaluator returns 2,304 encrypted four-bit pieces for 576 BF16 words. The test driver decrypts them for verification. Reuse for subsequent encrypted attention would require a suitable numeric representation.

| Online request | Output width | Median local time | Reference | BF16 coordinate mismatches |
| --- | ---: | ---: | --- | ---: |
| 88 bytes, four encrypted nibbles | 576 | 6.52 s | CPU-derived table | 0 / 1,728 |
| 64 bytes, one encrypted ID | 576 | 6.91 s | CPU-derived table | 0 / 1,728 |
| 64 bytes, one encrypted ID | 576 | 5.80 s | RTX-derived table | 0 / 1,728 |
| 64 bytes, one encrypted ID | 576 | 5.94 s | Live SGLang modules | 0 / 1,728 |

Evaluation used four reserved Modal CPUs and TFHE-rs 1.4.3 legacy WOPBS parameters. The legacy cryptographic parameters provide a feasibility benchmark. A production security assessment is still required. The single-process local timer includes client encryption, binary request serialization, server evaluation and test decryption. Cold setup for the live-module run was 1.07 s for key generation and conversion. Uncompressed server keys had a serialized size of 394,592,448 bytes, including the key-switching key. At an ideal 100 Mbit/s, transmitting those keys would take 31.57 s. This is a transfer estimate. The 64-byte request would occupy 155 bytes in the earlier test's JSON envelope. The public projected table occupies 56,623,104 bytes and the padded lookup representation occupies 1,207,959,552 bytes. [Narrow encoding comparison](https://modal.com/apps/ai-team-core/main/ap-Yl1Hh2cadAwAsu9KAoddPZ) · [Full-width nibble run](https://modal.com/apps/ai-team-core/main/ap-kxb02zSPp8lUtqHUpPZi8N) · [Scalar ID run](https://modal.com/apps/ai-team-core/main/ap-8n0uDCUHZECX65nm1Panfz) · [RTX-reference encrypted lookup](https://modal.com/apps/ai-team-core/main/ap-NnHR5NrpazsIePgIdQMH7q)

**Reference precision.** The initial CPU reference rounds intermediate normalization values to BF16, then projects with FP32 accumulation and BF16 output. A batch-one RTX reference uses SGLang's CUDA RMSNorm kernel and a packed QKV matrix. Across the entire vocabulary, 12,623,570 of 28,311,552 projected coordinates differed in their BF16 representation. This is a numerical comparison of two plaintext execution paths. We reran the encrypted lookup with the GPU-derived table. [RTX table comparison](https://modal.com/apps/ai-team-core/main/ap-XFSHVmaJZ5040P0HP6PAWo)

**In-engine verification.** A first untagged debug hook wrote every one-token pass to a shared filename and reported incorrect mismatches. The corrected probe records the input ID at the embedding layer and writes the first QKV module's output under that ID. Across three repetitions of each public ID, every one of the 576 captured Q values matched both the standalone CUDA table and a second table generated using the live SGLang modules. The final encrypted run used the table built with the live modules and recovered all sampled coordinates exactly. Hooked runs were kept separate from latency measurements. [Encrypted live-module table run](https://modal.com/apps/ai-team-core/main/ap-QRZjh2lT8GNjVeB2DYVju3) [Initial probe](https://modal.com/apps/ai-team-core/main/ap-F1pTPCo2AmAlqL0uB0nOMT) · [Token-tagged engine check](https://modal.com/apps/ai-team-core/main/ap-8Kcayt0Bube2MJYYEJP9Zr)

**Online multiplication control.** The independent OpenFHE path selects a normalized embedding privately and computes all Q matrix products on ciphertexts. It sends 192 selector ciphertexts per token (251,893,824 bytes), with 125,867,608 bytes of session material. The initial CPU reference took a median 39.69 s for selection and 4.32 s for multiplication, including online encoding of public weights. All sampled outputs matched that CPU reference after BF16 rounding. With CUDA-derived normalized embeddings and Q as the reference, the full check took a median 52.75 s with zero BF16 mismatches for the three sampled IDs. [CUDA-reference OpenFHE run](https://modal.com/apps/ai-team-core/main/ap-TLZxGqU2GUKgUj2UJTI8HR)

This control uses its own CKKS selectors. The 64-byte TFHE query has no implemented conversion to this path. [OpenFHE CPU reference](https://modal.com/apps/ai-team-core/main/ap-9Fh3kuRbcM87YNVqZvfwou)

Run from the experiments directory with the `ai-team-core` Modal profile. Prepare the public table before running CPU experiments; generate the RTX table before selecting `--gpu-table` or `--capture`. Only checkpoint-derived model material is persisted in the Modal volume.

```sh
export MODAL_PROFILE=ai-team-core
modal run projection_prepare_modal.py
modal run projection_plaintext.py
modal run projection_plaintext.py --kernel
modal run projection_plaintext.py --build-table
modal run projection_fhe_modal.py --width 4
modal run projection_fhe_modal.py --width 576 --bits 16 --engine-table
modal run projection_online.py --gpu-table
```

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

## Live SGLang integration

The [integration plan](../INTEGRATION_PLAN.md) tracks each gate. Reproduce the named-model HTTP test from the repository root using a Modal environment configured for the ai-team-core workspace.

```sh
modal run experiments/generation_oracle.py
modal run experiments/build_session.py
modal run experiments/integration_http.py
modal run experiments/online_transformer.py
```

The first two commands create the public continuation table, pinned client tokenizer and Linux evaluator on the shared Modal volume. The HTTP test launches ordinary SGLang and then the experimental server, uploads evaluation keys and exercises the client on loopback. The final command independently exercises online OpenFHE arithmetic on a small causal transformer.

## Online SmolLM2 first-block experiments

The [integration plan](../INTEGRATION_PLAN.md) records the pass and failure criteria. The public calibration prompts expose only synthetic test data. The capture and replay commands use the pinned SGLang GPU container. The OpenFHE experiments run on CPU. The replay replaces the second prompt position at a single module boundary, then SGLang computes all subsequent operations and decode steps normally.

```sh
modal run experiments/block_capture.py::main
modal run experiments/block_attention.py --degree 63
modal run experiments/block_attention.py --degree 127
modal run experiments/block_capture.py::test_replay --degree 127
modal run experiments/block_rounding.py
modal run experiments/block_attention.py --assisted
modal run experiments/block_capture.py::test_replay --assisted
modal run experiments/block_mlp.py::test_mlp
modal run experiments/block_capture.py::test_replay --mlp
```

The MLP starts from the recorded, normalized activation. Attention starts from post-RoPE queries and keys and projected values. These benchmarks isolate the two operators. The interactive control decrypts head scores on the client, applies the tested rounding convention and sends encrypted coefficients back. Its serialized byte count excludes protocol framing and its timing excludes network transfer.

To reproduce the private score-lookup and integer-conversion tests, run the following after capturing the block. Both tests use all nine heads on the three captured prompts.

```sh
modal run experiments/build_session.py --score
modal run experiments/block_score_lookup.py
modal run experiments/block_scheme_switch.py
modal run experiments/block_scheme_switch.py --tight
```

The lookup benchmark supplies an encrypted integer address directly. The conversion benchmark independently computes an encrypted address using OpenFHE's CKKS-to-FHEW scheme switch. Its readout decrypts the integer for verification. The two experiments use distinct ciphertext formats and keys.

To exercise the cross-library switching key, first run the capture described above and then run these commands in the same Modal workspace.

```sh
modal run experiments/build_session.py --bridge
modal run experiments/block_scheme_switch.py --bridge
```

The client creates a switching key for its two independently generated secrets. The test computes encrypted dot products in OpenFHE, converts the encrypted scores into LWE ciphertexts, and passes the ciphertext masks and bodies to the Rust evaluator. Rust switches the encryption key and performs the coefficient lookup. The diagnostic decrypts returned coefficients to check the attention values. All roles share one benchmark host. This experiment measures arithmetic interoperability.

```sh
modal run experiments/block_scheme_switch.py --bridge --narrow
modal run experiments/block_capture.py::test_replay --bridge-span 32
modal run experiments/block_score_lookup.py --bridge-binary
modal run experiments/block_scheme_switch.py --roundtrip
modal run experiments/block_capture.py::test_replay --roundtrip
```

The round-trip experiment uses the fixed [−16,16) score grid. The client generates an independent CKKS output key and encrypts the captured value tensors under it. Rust emits encrypted coefficient bits. OpenFHE packs these bits, reconstructs the weights and computes the weighted sum. The measurement client decrypts the resulting attention outputs for comparison and replay.

## Packaged demo acceptance

The Linux x86-64 v0.1.0a0 release packages the table, tokenizer and static native worker. A clean Python 3.12 container installed the wheel with its demo extra. With outbound networking disabled, the CLI returned [28, 339, 5248] for Hello and [28] for Paris with one output token. A multi-token prompt exited unsuccessfully before session setup. [CPU acceptance run](https://modal.com/apps/ai-team-core/main/ap-YE8su331QIdETInf93IxGM)

To rebuild the Linux wheel on x86-64 Linux using Rust 1.91, Python with the wheel module, and uv:

```sh
RUSTFLAGS='-C target-feature=+crt-static' cargo build --locked --release --manifest-path experiments/seeded/Cargo.toml --target x86_64-unknown-linux-gnu --bin session
python scripts/native_notices.py > /tmp/sglang-native-notices.txt
uv build --wheel
python scripts/bundle_linux_wheel.py dist/*-any.whl experiments/seeded/target/x86_64-unknown-linux-gnu/release/session /tmp/sglang-native-notices.txt
```

## Portable encrypted lookup

The portable bundle holds three greedy continuations per input token. SGLang runs during compilation. At request time the client tokenizes locally, encrypts its selection and decrypts the answer. The compact CPU mode transfers a 24-byte selector after uploading session evaluation keys. The linear mode encrypts one indicator per vocabulary row, transfers no evaluation keys and performs the sum on the selected PyTorch device. The Qwen response is 245,880 ciphertext bytes in either mode. Sizes exclude HTTP and base64.

The first Qwen2.5-0.5B build used ordinary batched BF16 generation. The CPU lookup matched the stored result on all three prompts. Live SGLang generated a different third token on Paris on both NVIDIA hosts. A second bundle used deterministic generation on an L4 across all 151,665 rows. Compare independent single-request generations with the public bundle before extending the accuracy claim to another configuration. [Original L4 results](results/portability_l4.json) · [Original RTX results](results/portability_rtx-pro-6000.json)

With the project installed and a bundle downloaded, run the following command from the checkout to compare device results with its stored rows. The benchmark includes client encryption, loopback HTTP, server evaluation and client decryption. Session creation is outside the timer.

```sh
python experiments/device_lookup.py --device mps --bundle ./qwen25-05b Hello Paris Broker
```

The independent NVIDIA comparison also loads the checkpoint, runs live SGLang and checks a token ID above 65,535. The Modal runner reads the native worker and compiled bundle from the project's named volume. The RTX PRO 6000 run uses `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0` to select deterministic Triton matrix multiplication in SGLang 0.5.6.post2. Its default deterministic DeepGEMM path rejected that GPU during startup.

```sh
modal run experiments/model_portability.py --gpu RTX-PRO-6000 --directory /tables/model-bundles/qwen25-05b-det --device cuda --deterministic
```

| Public L4-compiled Qwen bundle | Three private requests vs. bundle | Same prompts vs. independent live SGLang | Observed seconds per private request |
| --- | --- | --- | --- |
| [NVIDIA L4, CUDA](results/portability_l4_det_cuda.json) | 3/3 | 3/3 | 52.3–52.7 |
| [NVIDIA RTX PRO 6000, CUDA](results/portability_rtx-pro-6000_det_cuda.json) | 3/3 | 2/3 | 31.3–31.6 |
| [Apple Silicon, Metal](results/portability_mps_qwen.json) | 3/3 | No live SGLang run | 14.1–14.6 |

The Qwen linear selector is 1,218,072 bytes. Timings include host-side expansion and client work. Even with deterministic inference, the L4 reference produced token 16 for the last Paris token and live RTX SGLang produced token 17. The private lookup reproduced the same L4 reference on both devices. The [SmolLM2 Metal measurements](results/portability_mps_smol.json) used the smaller 394,752-byte selector and took 4.6–4.9 seconds.

The installed Linux wheel also passed the [SmolLM2 CUDA check](results/portability_smol_rtx_cuda.json) on the RTX PRO 6000 with outbound networking disabled. The three decrypted rows matched the public table.

Comparing all 151,665 valid tokenizer IDs on the L4, ordinary batched preparation and deterministic preparation produced identical user-visible continuations for 129,537 inputs. The other 22,128 changed at one or more positions. This measures variation between two public SGLang references, independently of encryption. Use `python experiments/compare_bundles.py FIRST SECOND` with two local bundles for the same checkpoint and tokenizer. [Full-table comparison](results/qwen_l4_batched_vs_deterministic.json)

Preparing deterministic Qwen references on L4 and RTX PRO 6000 produced 139,133 identical visible continuations across 151,665 valid inputs. Of the 12,532 inputs with a difference, 5,377 diverged on the first token. For Paris the RTX-built table stores [11, 220, 17], matching the live RTX generation in the original cross-device comparison. The installed compact macOS client also recovered this RTX-built Paris row. [Full cross-device comparison](results/qwen_deterministic_l4_vs_rtx.json)

The RTX-built reference matched independent RTX SGLang generation for Hello, Paris and Broker on all nine output tokens. Each CUDA call took 29.7–30.7 seconds on the same host as the client and server. These three fixtures establish sample parity for the pinned configuration. [RTX reference validation](results/portability_rtx-pro-6000_det_cuda_rtx_reference.json)
