"""Encrypted two-token grouped-query attention on captured SmolLM2 block activations."""

import json
from pathlib import Path

import modal
from projection_model import REVISION

app = modal.App("sglang-pq-fhe-block-attention")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.13")
    .apt_install("libgomp1", "libgfortran5")
    .pip_install("openfhe==1.6.1.1.24.4")
    .env({"OMP_NUM_THREADS": "2"})
    .add_local_python_source("projection_model")
)


@app.function(image=image, volumes={"/tables": volume}, cpu=4, memory=8192, timeout=900)
def run(degree, assisted):
    import time
    from math import exp, sqrt

    import numpy as np
    import openfhe as f

    folder = Path("/tables") / REVISION / "block"
    params = f.CCParamsCKKSRNS()
    params.SetBatchSize(1024)
    params.SetMultiplicativeDepth(13)
    params.SetScalingModSize(45)
    params.SetSecurityLevel(f.HEStd_128_classic)
    ctx = f.GenCryptoContext(params)
    for flag in (f.PKE, f.KEYSWITCH, f.LEVELEDSHE, f.ADVANCEDSHE):
        ctx.Enable(flag)
    keys = ctx.KeyGen()
    ctx.EvalMultKeyGen(keys.secretKey)
    shifts = [16 << i for i in range(6)]
    ctx.EvalRotateKeyGen(keys.secretKey, shifts)

    def encrypt(heads):
        slots = np.zeros((64, 16))
        slots[:, :9] = heads.T
        return ctx.Encrypt(
            keys.publicKey, ctx.MakeCKKSPackedPlaintext(slots.ravel().tolist())
        )

    def decrypt(ct):
        pt = ctx.Decrypt(keys.secretKey, ct)
        pt.SetLength(1024)
        return np.array(pt.GetRealPackedValue()).reshape(64, 16)[:, :9].T

    def bf(x):
        bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)

    def metric(x, ref):
        return {
            "max_abs": float(np.max(abs(x - ref))),
            "rmse": float(np.mean((x - ref) ** 2) ** 0.5),
            "bf16_mismatches": int(np.count_nonzero(bf(x) != bf(ref))),
            "coordinates": x.size,
        }

    with np.load(folder / "weights.npz") as file:
        weights = dict(file)
    mode = "assisted" if assisted else f"degree{degree}"
    reports = []
    for fixture in range(3):
        a = np.load(folder / f"{fixture}-attention.npz")
        q = a["in0"].reshape(2, 9, 64)
        k, v = [
            np.repeat(a[name].reshape(2, -1, 64), 9 // (a[name].size // 128), axis=1)
            for name in ("in1", "in2")
        ]
        query, key0, key1, val0, val1 = map(encrypt, (q[1], k[0], k[1], v[0], v[1]))
        start = time.perf_counter()
        score = ctx.EvalMult(query, ctx.EvalSub(key1, key0))
        for shift in shifts:
            score = ctx.EvalAdd(score, ctx.EvalRotate(score, shift))
        score = ctx.EvalMult(score, 1 / sqrt(64))
        # Fixed public interval independent of the prompt. Record out-of-range heads.
        client_bytes = 0
        if assisted:
            # Diagnostic interactive protocol. Client receives only encrypted head scores
            # and re-encrypts the rounded numerator coefficients with the same public key.
            client_bytes += len(f.Serialize(score, f.BINARY))
            delta = decrypt(score)[:, 0]
            exponents = np.exp(np.stack([-np.maximum(delta, 0), np.minimum(delta, 0)]))
            scaled = bf(exponents) / exponents.sum(axis=0)
            coeff = [encrypt(np.repeat(w[:, None], 64, axis=1)) for w in scaled]
            client_bytes += sum(len(f.Serialize(ct, f.BINARY)) for ct in coeff)
            out = ctx.EvalAdd(
                ctx.EvalMult(coeff[0], val0), ctx.EvalMult(coeff[1], val1)
            )
        else:
            weight = ctx.EvalChebyshevFunction(
                lambda x: 1 / (1 + exp(-x)), score, -32.0, 32.0, degree
            )
            out = ctx.EvalAdd(val0, ctx.EvalMult(weight, ctx.EvalSub(val1, val0)))
        elapsed = time.perf_counter() - start
        decoded = decrypt(out)
        np.save(folder / f"attention-{mode}-{fixture}.npy", decoded)
        logits = (q[1] * (k[1] - k[0])).sum(axis=1) / 8
        exact = v[0] + (v[1] - v[0]) / (1 + np.exp(-logits[:, None]))
        ref = a["out"].reshape(2, 9, 64)[1]
        block = np.load(folder / f"{fixture}-block.npz")

        def finish(attn, fixture):
            resid = bf(
                np.load(folder / "input_embeddings.npy")[fixture, 1]
                + bf(bf(attn.flatten()) @ weights["self_attn.o_proj.weight"].T)
            )
            norm = bf(
                resid
                / np.sqrt(np.mean(resid**2) + 1e-5)
                * weights["post_attention_layernorm.weight"]
            )
            gate, up = [
                bf(norm @ weights[f"mlp.{op}_proj.weight"].T) for op in ("gate", "up")
            ]
            act = bf(gate / (1 + np.exp(-gate)) * up)
            return bf(resid + bf(act @ weights["mlp.down_proj.weight"].T))

        target = bf(block["out0"][1] + block["out1"][1])
        reports.append(
            {
                "fixture": fixture,
                "extra_ciphertext_bytes": client_bytes,
                "server_ms": elapsed * 1000,
                "score_min": float(logits.min()),
                "score_max": float(logits.max()),
                "outside_domain": int(np.sum(abs(logits) > 32)),
                "attention_vs_float": metric(decoded, exact),
                "attention_vs_sglang": metric(decoded, ref),
                "block_plain_tail": metric(finish(decoded, fixture), target),
                "block_control": metric(finish(ref, fixture), target),
            }
        )
    volume.commit()
    return {
        "revision": REVISION,
        "method": mode,
        "polynomial_degree": None if assisted else degree,
        "interval": [-32, 32],
        "ring": ctx.GetRingDimension(),
        "results": reports,
    }


@app.local_entrypoint()
def main(degree: int = 127, assisted: bool = False):
    result = run.remote(degree, assisted)
    mode = "assisted" if assisted else f"degree{degree}"
    Path(__file__).with_name("results").joinpath(
        f"block_attention_{mode}.json"
    ).write_text(json.dumps(result, indent=2) + "\n")
    print(result)
