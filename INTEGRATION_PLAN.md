# Encrypted inference integration plan

The release target is a client-held key, an SGLang launch flag, encrypted prompt and generation, and unchanged greedy tokens on published tests. Compare cold and warm requests with ordinary SGLang, including setup traffic, client processing, transport and time to the first readable token. The desired added latency is at most 15 ms. Report prompt length, model, device and generation settings with each claim.

| Step | Work and acceptance test | Status |
| --- | --- | --- |
| 1 | Establish a named-model generation oracle. Exercise a pinned SGLang engine on the RTX PRO 6000. Record exact token IDs and independently repeated greedy results. | Passed on RTX PRO 6000 |
| 2 | Separate client key generation, encryption and decryption from the server evaluator. Exchange serialized artifacts between independent processes. Verify ciphertext through the actual request path. | Passed |
| 3 | Add the opt-in server route and compatible client. Exercise local tokenization, session setup, encrypted input, encrypted output, local decoding, malformed requests and scope limits. | Passed |
| 4 | Run an end-to-end named-model control. Start with the full vocabulary of single-token prompts and bounded greedy continuations compiled from SGLang. Record preparation, setup, traffic, correctness and timings. This control qualifies the transport and finite lookup path. | Passed for the bounded control |
| 5 | Test the online encrypted transformer path independently. Validate prefill, positional operations, attention, residuals, normalization, MLP, encrypted KV reuse, output head and greedy decode against a matched plaintext model. Require actual multi-token prompts and continuations. | Passed on the two-dimensional research fixture |
| 6 | Evaluate release gates on supported configurations. Verify ordinary requests with the flag off, all supported encrypted options with it on, key isolation, retry behavior, output parity, cold and warm latency, model coverage and hardware coverage. Keep unsupported combinations explicit. | Concurrent sessions and retry passed. Latency gate failed. General model and GPU coverage open. |

## Execution log

The existing experiments verified a private query projection for SmolLM2-135M. A compact 64-byte request needed about 395 MB of session material and seconds of CPU work. No full encrypted transformer backend had been validated at the start of this plan. [Prior experiments](experiments/README.md#first-projection-at-model-vocabulary-size)

1. SGLang computed three greedy tokens for every one of 49,152 possible single-token prompts in 33.44 seconds. All independently repeated fixture requests matched. [Raw oracle measurements](experiments/results/generation_oracle.json)

2. Built the fixed-format TFHE-rs client and evaluator commands. The client writes its 2,048-coefficient secret in a private temporary directory. The HTTP registration carries only the three evaluation-key arrays. The evaluator accepts one 24-byte encrypted ID and returns twelve encrypted nibbles. [Native build](https://modal.com/apps/ai-team-core/main/ap-10QnrnvtxBDR4OKAiX5oH9)

3. Added an opt-in route to the pinned SGLang HTTP application and an owning client session. The encrypted backend runs as a subprocess and has its own per-session queue. SGLang compiled the public oracle through its scheduler; encrypted online lookups use this separate worker. The live regression starts separate flag-off and flag-on servers.

4. Six fresh encrypted requests exactly matched the three fixture continuations. Setup transferred 394,592,256 bytes in 2.32 s. Each 89-byte JSON query returned 196,704 ciphertext bytes in 1.46–1.83 s. Ordinary completions agreed across flag modes. Invalid requests and expired handles were rejected. [Initial HTTP results](experiments/results/integration_http_initial.json)

5. OpenFHE evaluated a one-layer, two-dimensional causal model on two prompts and two subsequent decode inputs per prompt. The server function retained encrypted keys and values across steps. All eight greedy decisions matched an independent reference using exact softmax, RMS normalization and GELU. Maximum absolute logit difference was 0.000831. CPU evaluation took 1.33–2.98 s per position. This in-process numerical fixture uses client-supplied encrypted embeddings and a separate protocol from the live SmolLM2 route. [Online results](experiments/results/online_transformer.json)

6. Two clients with independently generated keys completed overlapping requests correctly. Resending the identical encrypted request in the original session also decrypted correctly. The repeated HTTP run passed all earlier checks. [Repeat and concurrency measurements](experiments/results/integration_http.json)

## Work required for general SGLang inference

| Dependency order | Experiment and decision criterion |
| --- | --- |
| Named-model online block | Compare one full SmolLM2 block on a multi-token prompt against captured SGLang activations. Include RoPE, grouped-query attention, causal masking, SwiGLU and normalization using the checkpoint weights. Record error, memory, multiplicative depth and time per operator. |
| Encrypted generation | Chain the checkpoint's blocks with a measured noise and refresh budget. Retain per-layer encrypted KV state, return encrypted logits or an encrypted token and compare greedy output across a published prompt corpus. |
| Scheduler integration | Carry private prefill and decode through SGLang request admission, batching, cancellation and KV reclamation. Test overlapping users with distinct keys and define explicit capabilities for each sampling and streaming mode. |
| GPU kernels and release | Run CPU and GPU backends on identical ciphertexts and check decrypted results. Benchmark warm and cold requests against matched plaintext prompts, tokenizer settings, output lengths and concurrency. Publish supported model/device pairs and only claim the 15 ms target where measured. |

The current numerical fixture uses approximate nonlinearities and a two-token vocabulary. Its narrow token agreement gives no general guarantee of unchanged model accuracy. The named-model route also requires an executable for the client's platform. Browser key preparation and time from page load to the first usable session remain unmeasured.
