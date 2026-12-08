"""Full-width encrypted SwiGLU MLP from a captured SmolLM2 block input."""

import json
from pathlib import Path

import modal
from projection_model import REVISION

app = modal.App("sglang-pq-fhe-block-mlp")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.13")
    .apt_install("libgomp1", "libgfortran5")
    .pip_install("openfhe==1.6.1.1.24.4")
    .env({"OMP_NUM_THREADS": "2"})
    .add_local_python_source("projection_model")
)


@app.function(
    image=image, volumes={"/tables": volume}, cpu=8, memory=16384, timeout=1800
)
def mlp(fixture):
    from math import exp
    from time import perf_counter

    import numpy as np
    import openfhe as f

    folder = Path("/tables") / REVISION / "block"
    with np.load(folder / "weights.npz") as weights:
        gate, up, down = [
            weights[f"mlp.{name}_proj.weight"] for name in ("gate", "up", "down")
        ]
    captured = np.load(folder / f"{fixture}-mlp.npz")
    x, target = captured["in0"][1], captured["out"][1]
    width = len(x)
    rows, lanes = 1024, 32
    params = f.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(13)
    params.SetScalingModSize(45)
    params.SetBatchSize(rows * lanes)
    params.SetSecurityLevel(f.HEStd_128_classic)
    ctx = f.GenCryptoContext(params)
    for feat in (f.PKE, f.KEYSWITCH, f.LEVELEDSHE, f.ADVANCEDSHE):
        ctx.Enable(feat)
    keys = ctx.KeyGen()
    ctx.EvalMultKeyGen(keys.secretKey)
    shifts = [2**i for i in range(15)]
    ctx.EvalRotateKeyGen(keys.secretKey, shifts)

    def encode(array):
        return ctx.MakeCKKSPackedPlaintext(array.ravel().tolist())

    tiled = np.zeros((rows, lanes))
    tiled[:width] = x[:, None]
    encrypted = ctx.Encrypt(keys.publicKey, encode(tiled))

    def expand(ct, shifts):
        for shift in shifts:
            ct = ctx.EvalAdd(ct, ctx.EvalRotate(ct, shift))
        return ct

    def linear_tile(weight, i):
        tile = np.zeros((rows, lanes))
        chunk = weight[i : i + lanes].T
        tile[:width, : chunk.shape[1]] = chunk
        return expand(ctx.EvalMult(encrypted, encode(tile)), shifts[5:])

    start = perf_counter()
    total = None
    for i in range(0, len(gate), lanes):
        g = linear_tile(gate, i)
        u = linear_tile(up, i)
        activated = ctx.EvalChebyshevFunction(
            lambda t: t / (1 + exp(-t)), g, -16.0, 16.0, 63
        )
        mid = ctx.EvalMult(activated, u)
        tile = np.zeros((rows, lanes))
        chunk = down[:, i : i + lanes]
        tile[:width, : chunk.shape[1]] = chunk
        partial = ctx.EvalMult(mid, encode(tile))
        total = partial if total is None else ctx.EvalAdd(total, partial)
    result = expand(total, shifts[:5])
    seconds = perf_counter() - start
    pt = ctx.Decrypt(keys.secretKey, result)
    pt.SetLength(rows * lanes)
    got = np.asarray(pt.GetRealPackedValue()).reshape(rows, lanes)[:width, 0]
    assert np.isfinite(got).all()
    np.save(folder / f"mlp-fhe-{fixture}.npy", got)
    volume.commit()
    g = gate @ x
    ref = down @ ((g / (1 + np.exp(-g))) * (up @ x))
    return {
        "fixture": fixture,
        "dimensions": [width, len(gate), width],
        "level": result.GetLevel(),
        "gate_min": float(g.min()),
        "gate_max": float(g.max()),
        "outside_domain": int(np.sum(abs(g) > 16)),
        "ring": ctx.GetRingDimension(),
        "seconds": seconds,
        "rmse_sglang": float(np.mean((got - target) ** 2) ** 0.5),
        "max_abs_sglang": float(np.max(abs(got - target))),
        "max_abs_float": float(np.max(abs(got - ref))),
        "control_max_abs_sglang": float(np.max(abs(ref - target))),
    }


@app.local_entrypoint()
def test_mlp(fixture: int = 0):
    result = mlp.remote(fixture)
    Path(__file__).with_name("results").joinpath(
        f"block_mlp_{fixture}.json"
    ).write_text(json.dumps(result, indent=2) + "\n")
    print(result)
