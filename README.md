# sglang_pq_fhe

An experimental project to integrate fully homomorphic encryption (FHE) with SGLang using OpenFHE and custom GPU kernels. The goal is for clients to retain their decryption keys while a server evaluates a model with visible weights on encrypted inputs. The server can observe request timing and input length.

The project is in the research stage. Matching plaintext SGLang latency and throughput is a performance target. The first planned benchmark platform is a single NVIDIA RTX PRO 6000 on Modal.

Original project code is licensed under [Apache-2.0](LICENSE).
