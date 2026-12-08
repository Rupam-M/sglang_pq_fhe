# sglang_pq_fhe

An experimental project to integrate fully homomorphic encryption (FHE) with SGLang using OpenFHE and custom GPU kernels. The goal is for clients to retain their decryption keys while a server evaluates a model with visible weights on encrypted inputs. The server can observe request timing and input length.

The project is in the research stage. Matching plaintext SGLang latency and throughput is a performance target. Plaintext SGLang measurements use one NVIDIA RTX PRO 6000 on Modal. The encrypted reference implementations run on CPU.

Original project code is licensed under [Apache-2.0](LICENSE).

## Experiment tracker

The [experiment log](experiments/README.md) records benchmark runs, accuracy checks, hardware, reproduction commands, and open research questions. The latest experiments use the complete SmolLM2-135M vocabulary and the first attention query projection. They track request bytes, reusable evaluation keys, numerical agreement, and latency separately.
