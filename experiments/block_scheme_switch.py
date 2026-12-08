"""Convert encrypted checkpoint attention scores to OpenFHE integer ciphertexts."""

import json
from pathlib import Path
from time import perf_counter

import modal
from projection_model import REVISION

app = modal.App("sglang-pq-fhe-score-conversion")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.13")
    .apt_install("libgomp1", "libgfortran5")
    .pip_install("openfhe==1.6.1.1.24.4")
    .env({"OMP_NUM_THREADS": "2"})
    .add_local_python_source(
        "projection_model", "score_bridge", "score_table", "score_return"
    )
)


@app.function(
    image=image, cpu=4, memory=24576, timeout=900, volumes={"/tables": volume}
)
def run(tight, bridge=False, narrow=False, roundtrip=False):
    import numpy as np
    import openfhe as f

    qrows, first, second = [], [], []
    for i in range(3):
        with np.load(
            Path("/tables") / REVISION / "block" / f"{i}-attention.npz"
        ) as cap:
            qrows.extend(cap["in0"][1].reshape(9, 64))
            k = np.repeat(cap["in1"].reshape(2, 3, 64), 3, axis=1)
            first.extend(k[0])
            second.extend(k[1])
    q, k0, k1 = map(np.array, (qrows, first, second))
    params = f.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(5)
    params.SetScalingModSize(50)
    params.SetFirstModSize(60)
    params.SetScalingTechnique(f.FIXEDAUTO)
    params.SetSecurityLevel(f.HEStd_128_classic)
    params.SetBatchSize(32)
    cc = f.GenCryptoContext(params)
    for feature in (f.PKE, f.KEYSWITCH, f.LEVELEDSHE, f.SCHEMESWITCH):
        cc.Enable(feature)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    switch = f.SchSwchParams()
    switch.SetSecurityLevelCKKS(f.HEStd_128_classic)
    switch.SetSecurityLevelFHEW(f.STD128)
    switch.SetCtxtModSizeFHEWLargePrec(29)
    switch.SetCtxtModSizeFHEWIntermedSwch(43)
    switch.SetNumSlotsCKKS(32)
    sk = cc.EvalCKKStoFHEWSetup(switch)
    lwe = cc.GetBinCCForSchemeSwitch()
    cc.EvalCKKStoFHEWKeyGen(keys, sk)
    modulus = (1 << 29) // (2 * lwe.GetBeta())
    assert modulus >= 1 << 20
    if tight:
        modulus = 1 << 20
    cc.EvalCKKStoFHEWPrecompute(1.0 / modulus)

    def encrypt(column):
        return cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(column.tolist()))

    total = None
    dot_seconds = 0
    for col in range(64):
        a, b, c = (encrypt(x[:, col]) for x in (q, k0, k1))
        start = perf_counter()
        prod = cc.EvalMult(a, cc.EvalSub(c, b))
        total = prod if total is None else cc.EvalAdd(total, prod)
        dot_seconds += perf_counter() - start
    start = perf_counter()
    span = 32.0 if narrow else 64.0
    multiplier = (1 << 20) / (8 * span)
    addr = cc.EvalAdd(cc.EvalMult(total, multiplier), 524288.0)
    ct = cc.EvalCKKStoFHEW(addr, 27)
    seconds = perf_counter() - start
    expected = np.rint(
        524288
        + multiplier
        * np.sum(q.astype(float) * (k1.astype(float) - k0.astype(float)), axis=1)
    ).astype(int)
    if bridge:
        from score_bridge import evaluate

        assert np.all((0 <= expected) & (expected < 1 << 20))
        result = evaluate(
            f,
            sk,
            ct,
            Path("/tables") / REVISION / "block",
            expected,
            span=span,
            roundtrip=roundtrip,
        )
        volume.commit()
        return result
    actual = np.array([lwe.Decrypt(sk, item, modulus) for item in ct], dtype=int)
    # Client-side readout to measure how address errors affect the tested activation.
    mismatches = 0

    def bf(x):
        bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)

    for i, group in enumerate(actual.reshape(3, 9)):
        with np.load(
            Path("/tables") / REVISION / "block" / f"{i}-attention.npz"
        ) as cap:
            v = np.repeat(cap["in2"].reshape(2, 3, 64), 3, axis=1)
            delta = (group - 524288) / 16384.0
            exps = np.exp(np.stack([-np.maximum(delta, 0), np.minimum(delta, 0)]))
            scale = 1 << 23
            coeff = np.rint(bf(exps) / exps.sum(axis=0) * scale) / scale
            predicted = bf((coeff[:, :, None] * v).sum(axis=0))
            mismatches += int(
                np.count_nonzero(predicted != cap["out"][1].reshape(9, 64))
            )
    return {
        "bf16_mismatches_plain_readout": mismatches,
        "scores": len(actual),
        "exact": int(np.sum(actual == expected)),
        "max_address_error": int(np.max(abs(actual - expected))),
        "address_errors": (actual - expected).tolist(),
        "dot_seconds": dot_seconds,
        "conversion_seconds": seconds,
        "integer_plaintext_modulus": modulus,
        "ring": cc.GetRingDimension(),
    }


@app.local_entrypoint()
def main(
    tight: bool = False,
    bridge: bool = False,
    narrow: bool = False,
    roundtrip: bool = False,
):
    if roundtrip:
        bridge = narrow = True
    if narrow and not bridge:
        raise ValueError("narrow is a bridge test option")
    result = run.remote(tight or bridge, bridge, narrow, roundtrip)
    name = "block_scheme_switch_tight.json" if tight else "block_scheme_switch.json"
    if bridge:
        name = "block_score_bridge_narrow.json" if narrow else "block_score_bridge.json"
    if roundtrip:
        name = "block_score_roundtrip.json"
    Path(__file__).with_name("results").joinpath(name).write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)
