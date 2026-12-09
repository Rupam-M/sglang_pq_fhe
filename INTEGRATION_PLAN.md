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

7. Captured the first decoder block on three two-token SmolLM2 prompts in live BF16 SGLang on the RTX PRO 6000. Two prompts share the final token and differ in their first token. Each capture includes the rotated queries and keys, values, attention output, MLP boundary and residual stream. [Capture shapes and token IDs](experiments/results/block_capture.json)

8. Degree-63 encrypted attention on all nine heads took 2.39–2.75 s per prompt. Against SGLang the maximum absolute error was 0.000851 and 483/1,728 rounded BF16 values differed. The plaintext block reconstruction also failed its control. A post-forward hook can observe an already updated residual, so the next run uses original checkpoint embeddings and tests model-level effects by replaying attention in SGLang. [First attempt](experiments/results/block_attention.json)

9. Degree 127 reduced the count of attention coordinates differing from SGLang after BF16 rounding to 278/1,728. Using original embeddings reduced the plaintext block control's maximum error from 10.44 to 0.125. Residual floating-point and BF16 kernel differences still affect this independent reconstruction. [Refined results](experiments/results/block_attention_degree127.json)

10. Replayed the degree-127 attention at layer zero, position one, then let ordinary SGLang finish the model and generate three tokens. Two prompts matched. The prompt [808, 28] changed its first generated token from 260 to 284. This fails the unchanged-output requirement with just one attention replacement. [Generated token IDs](experiments/results/block_replay_degree127.json)

11. Reproduced the kernel's rounding in plaintext. Rounding the unnormalized exponential weights to BF16 for the numerator and retaining full precision in the denominator matched all 1,728 captured SGLang coordinates. Ordinary floating-point attention differed on 277. The next control uses a client-assisted rounding round trip to isolate its cost and generation effects. [Arithmetic comparison](experiments/results/block_rounding.json)

12. Evaluated the checkpoint's entire 576→1,536→576 SwiGLU MLP from one encrypted input activation. The gate and up projections, degree-63 SiLU, product and down projection ran without intermediate decryption. Evaluation took 155.59 s on CPU. Maximum absolute output error was 0.000211 versus floating point and 0.0542 versus live BF16 SGLang. [MLP result](experiments/results/block_mlp_0.json)

13. The diagnostic with client-assisted score rounding reproduced every tested attention coordinate after BF16 conversion. It required 45,096,449 additional serialized ciphertext bytes per prompt and 1.35–1.65 s of in-process work even before adding real network time. This excludes session setup. [Interactive control](experiments/results/block_attention_assisted.json)

14. Simulated a uniform quantized attention score in the public range [−32,32). A 16-bit score still produced 83 BF16 mismatches, while 20 and 24 bits reproduced the three fixtures exactly. This is a plaintext precision test for a prospective private rounding operator. General correctness, ciphertext conversion, and latency remain open. [Score precision sweep](experiments/results/block_rounding.json)

15. Full-model replay recovered all nine of the SGLang continuation tokens across the three prompts with client-assisted attention rounding. Independently, replacing the MLP on its one tested prompt preserved all three continuation tokens. Both replays use plaintext SGLang for subsequent layers and decode steps. [Attention replay](experiments/results/block_replay_assisted.json) · [MLP replay](experiments/results/block_replay_mlp.json)

16. A server-side TFHE-rs lookup over 1,048,576 public rows returned the correct pair of fixed-point coefficients for all 27 separately encrypted score addresses. After decryption, applying those coefficients to the public fixture values reproduced all 1,728 BF16 coordinates. The lookup cost 3.48–4.15 s per head. The original native token lookup passed after extending the evaluator. [Private lookup and regression](experiments/results/block_score_lookup.json)

17. OpenFHE computed dot products on encrypted query and key components and switched 27 packed results to integer ciphertexts without intermediate decryption. The first run produced 25 exact addresses, with two differing by one. Conversion alone took 76 ms for the batch. A 32-bit FHEW ciphertext modulus exceeded the installed library's supported maximum, so this run used 29 bits. Its OpenFHE ciphertexts have different key material and representation from the independently tested Rust lookup. [Conversion result](experiments/results/block_scheme_switch.json)

18. With plaintext modulus 2²⁰ and fresh keys, 25/27 switched addresses matched exactly. Both off-by-one results preserved all tested BF16 attention values after a plaintext diagnostic readout. Packed address scaling and conversion took 82 ms, plus 866 ms for the encrypted dot products. [Repeat conversion and readout](experiments/results/block_scheme_switch_tight.json)

**Integration status.** The measured CPU path fails the 15 ms allowance before the first block completes. The online named-model release is blocked on a server-only circuit that carries compatible evaluation keys and ciphertexts through score conversion, coefficient lookup, weighted sums, normalization and the next layer. A subsequent integration must also preserve encrypted KV state. Compare the joined circuit against the recorded failing prompt before testing additional layers. The current named-model HTTP implementation remains the single-token table control.

19. Confirmed that the installed OpenFHE serializer exports the integer ciphertext's mask, body and modulus, and that the client can export its own key locally. Added a client-generated LWE switching key targeting the Rust evaluator's existing encryption key. The evaluator lifts the public ciphertext coefficients into the native torus, switches keys, then executes the 20-bit blind lookup. Acceptance compares final decrypted coefficients and BF16 attention coordinates on the three stored fixtures.

20. The joined evaluator consumed all 27 switched ciphertexts without a client callback. It matched 26/27 ideal coefficient pairs. The client readout differed at one of 1,728 BF16 coordinates. The additional switching key measured 213,915,600 bytes, and the CPU worker took 3.84–4.84 s per head. [First connected run](experiments/results/block_score_bridge.json)

21. With independent keys and a fixed [−16,16) score grid, all 27 pairs matched and the coefficient readout reproduced all 1,728 BF16 coordinates. The smaller range is specific to this experiment. The original seeded lookup modes also passed the 27-address regression and the ordinary three-token check. [Narrow-grid result](experiments/results/block_score_bridge_narrow.json) · [Native regression](experiments/results/block_bridge_regression.json)

22. Replayed the narrow-grid diagnostic in the pinned SGLang checkpoint on RTX PRO 6000. All nine continuation tokens matched, including the prompt that diverged with polynomial attention. This replay used the coefficient readout to construct the activation. The next test uses bit-encoded lookup outputs, converts them to an independent output CKKS key and multiplies by separately encrypted values. [Replay](experiments/results/block_replay_bridge32.json)

23. Completed the connected ciphertext path from encrypted post-RoPE queries and keys to attention outputs using independently encrypted values. The lookup returned 48 encrypted coefficient bits per head. OpenFHE packed those bits into CKKS, reconstructed both weights and applied them to the encrypted value vectors. The first decryption was the final attention output. All 1,728 coordinates reproduced SGLang after BF16 rounding. The 27 sequential lookups took 125.95 s in total, with another 116.29 s for return conversion and weighted sums across the three prompts. These stage timings exclude key setup, input encryption and network transport. [Connected attention](experiments/results/block_score_roundtrip.json)

The cross-library attention experiment resolves the representation gap for this two-position first-layer fixture. The live service still uses its bounded table. Extending the connected circuit to encrypted projections, normalization, the MLP, longer contexts and KV decoding remains open, as does the 15 ms latency target.

24. Replayed the decrypted final output of the connected encrypted attention circuit at the second prompt position in the actual checkpoint. All nine generated continuation tokens matched across the three fixtures. Subsequent SGLang layers and decode steps ran in plaintext. [Round-trip replay](experiments/results/block_replay_roundtrip.json)

25. Built a Linux x86-64 wheel for the bounded service and tested the installed CLI in a clean Python environment without network access at inference time. The wheel contains the known-answer table, tokenizer, native executable and its dependencies' notices. Users can run the local demo or connect their client to an SGLang server using the same public assets. [Quickstart](README.md#run-a-private-completion)

26. Published the [v0.1.0a0 Linux wheel and checksum](https://github.com/Rupam-M/sglang_pq_fhe/releases/tag/v0.1.0a0). Built the checked-in Dockerfile from the anonymous release URL and verified an encrypted completion with outbound networking disabled. The installed package also completed a live request on the RTX PRO 6000 SGLang service with no private artifact volume. The pinned SGLang default picked an incompatible attention backend on this GPU, so the documented server command selects Triton explicitly. [Public Dockerfile validation](https://modal.com/apps/ai-team-core/main/ap-oKIPb0vZpBajja7rth4lzU) · [Installed SGLang service validation](https://modal.com/apps/ai-team-core/main/ap-qMjyeEoPqEVtFu37InndvE)

27. Added a bundle compiler for SGLang text-generation checkpoints and a variable-width encrypted lookup worker. Model identity, revision, tokenizer digest, EOS IDs and vocabulary geometry now come from the bundle. Preparation uses SGLang engine options for device and backend selection. The v1 SmolLM2 artifact keeps its original wire format. The new format supports token IDs up to 1,048,575 with three output tokens. Full online encrypted generation for arbitrary prompts remains a separate open requirement.

28. Compiled Qwen2.5-0.5B with a 151,665-row vocabulary on NVIDIA L4. The native v2 lookup matched stored outputs on L4 and RTX PRO 6000, including input and output ID 65,545. Independent single-request SGLang generation differed from the batched table on the third token of Paris on both devices. The offline Linux wheel also passed on CPU. [L4](experiments/results/portability_l4.json) · [RTX](experiments/results/portability_rtx-pro-6000.json)

29. Added an opt-in linear homomorphic lookup using seeded additive LWE and PyTorch device arithmetic. Each 512-row tile combines encrypted selector coefficients with public table digits by matrix multiplication. Byte limbs and bounded integer accumulation preserve the native 64-bit ciphertext modulus. This mode omits the large evaluation-key upload and increases the per-request payload. The default TFHE mode retains its 24-byte selector.

30. On Apple Silicon the native TFHE worker reproduced the Qwen wide-ID fixture, and the Metal device backend matched all three SmolLM2 reference rows with freshly encrypted selectors. For the linear mode, model geometry determines request size and an arithmetic probe checks the selected PyTorch backend at startup. [Metal measurements](experiments/results/portability_mps_smol.json)

31. Rebuilt Qwen on L4 with deterministic SGLang. CUDA lookup and Metal lookup recovered identical public rows across the three prompts. Independent L4 generation agreed on all nine tokens. Live deterministic RTX PRO 6000 generation agreed on eight of nine tokens, with a difference at the last Paris token. The pinned RTX runtime required deterministic Triton matmul because its DeepGEMM implementation rejected the architecture. Test a bundle prepared and consumed on the same RTX configuration. [Device and accuracy results](experiments/README.md#portable-encrypted-lookup)

32. Packaged native Linux x86-64 and macOS arm64 wheels with Rust dependency notices. The clean Linux installation passed two encrypted CPU completion checks with networking disabled and rejected a multi-token request. The macOS wheel returned the deterministic Qwen Paris row on Metal from outside the checkout. [Linux packaging run](https://modal.com/apps/ai-team-core/main/ap-TpQUEqBUVN4bmaA2x8JUm8)

33. Compared all valid input rows of the deterministic and ordinary batched L4 references. Changing preparation settings changed at least one visible continuation token on 22,128 of 151,665 inputs, including 14,627 differences at the first token. Fix the checkpoint, hardware and generation settings when defining the accuracy reference. [Full vocabulary comparison](experiments/results/qwen_l4_batched_vs_deterministic.json)

34. Published v0.2.0a0 on GitHub. Built the checked-in Dockerfile from the public release URL, downloaded and checksum-verified the Qwen asset, then disabled outbound networking. SmolLM2 Hello returned [28, 339, 5248] and Qwen Paris returned [11, 220, 16] from separate sessions. [Public Dockerfile run](https://modal.com/apps/ai-team-core/main/ap-5eXMPqr3McSy1y2wTDvR59)

35. Prepared a second deterministic Qwen bundle on the RTX PRO 6000 and uploaded it with its own checksum. It recovered all nine output tokens from independent RTX SGLang generations for Hello, Paris and Broker. The two deterministic plaintext tables differed on 12,532 of 151,665 inputs. A chosen reference can serve multiple evaluation devices. Matching each device's native SGLang behavior can require a different reference. [RTX run](experiments/results/portability_rtx-pro-6000_det_cuda_rtx_reference.json) · [Full comparison](experiments/results/qwen_deterministic_l4_vs_rtx.json)

### Acceptance criteria for extending coverage

| Target | Evidence needed |
| --- | --- |
| Another checkpoint for bounded completion | Compile every valid token ID with a pinned model revision and tokenizer. Compare decrypted continuations against the bundle and independent live generations from the claimed reference configuration. Record EOS and high-ID cases. |
| Another accelerator | Run the arithmetic check and end-to-end encrypted requests on physical hardware. Record client platform, device backend, ciphertext sizes, request times and exact output IDs. Keep that backend unverified until a run succeeds. |
| Arbitrary private prompts | Execute a complete model forward pass on ciphertexts, including normalization, attention, activation and the output head, then demonstrate a second decode step using encrypted KV state. A table contains one-token contexts only. |
| Accuracy and latency parity | Specify the plaintext reference configuration. Compare output tokens across a published corpus and measure cold and warm requests against that configuration, including client crypto, setup, transfer and decryption. |
