# Experiment log

We are testing whether encrypted inference can preserve model outputs and stay within 15 ms of plaintext SGLang per warm request. The first measurements cover one embedding lookup in a single process. End-to-end generation, greedy token agreement, and accelerator compatibility still need measurement.

| Date | Experiment | Status | Finding |
| --- | --- | --- | --- |
| 2026-12-07 | [Private row selection and packing](#private-row-selection-and-packing) | Completed on CPU | Packing reduced the 32-row query from 32 ciphertexts to one. |
| 2026-12-07 | [Embedding width and request size](#embedding-width-and-request-size) | Completed on CPU | At width 4,096, a single-token request used 6.30 MB for a 16-row table. |
| 2026-12-07 | [Plaintext GPU baseline](#plaintext-gpu-baseline) | Canceled before allocation | Both RTX PRO 6000 requests ended without GPU timings. |
| 2026-12-07 | [Compact token requests](#compact-token-requests) | Completed on CPU | A 16-token batch fit in one ciphertext. A separate one-use setup reduced the single-token online body to 17 bytes. |
| 2026-12-07 | [Page load and overlapping selector preparation](#page-load-and-overlapping-selector-preparation) | Completed in Chrome and on Modal CPU | Background preparation reduced median exposed wait from 81 to 4 ms. First-session upload was 78.7 MB. |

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
