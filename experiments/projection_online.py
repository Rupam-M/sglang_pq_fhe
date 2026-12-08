"""Evaluate query weights on encrypted normalized embeddings, independently of the fused table."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import modal
from projection_model import REVISION

app = modal.App("sglang-pq-fhe-online-projection")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
image = (modal.Image.from_registry("ubuntu:24.04", add_python="3.13")
         .apt_install("libgomp1", "libgfortran5")
         .pip_install("openfhe==1.6.1.1.24.4", "numpy==2.2.6")
         .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
         .add_local_python_source("projection_model"))


@app.function(image=image, cpu=2, memory=8192, timeout=900, volumes={"/tables": volume})
def run(gpu_table: bool):
    import numpy as np
    import openfhe as fhe

    def load(name, shape):
        data = np.fromfile(Path("/tables") / REVISION / name, dtype="<u2").reshape(shape)
        return (data.astype("<u4") << 16).view("<f4")

    rows, width, lanes, stride = 49152, 576, 32, 1024
    prefix = "gpu_" if gpu_table else ""
    normalized = load(prefix + "normalized.bf16", (rows, width))
    weights = load("q_weights.bf16", (width, width))
    expected = load(prefix + "query.bf16", (rows, width))
    start = perf_counter()
    params = fhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(3)
    params.SetScalingModSize(50)
    params.SetSecurityLevel(fhe.HEStd_128_classic)
    ctx = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        ctx.Enable(feature)
    keys = ctx.KeyGen()
    capacity = ctx.GetRingDimension() // 2
    block = capacity // lanes
    assert rows % block == 0 and capacity % stride == 0
    row_shifts = [lanes << k for k in range(block.bit_length() - 1)]
    dot_shifts = [1 << k for k in range(stride.bit_length() - 1)]
    offsets = list(range(0, width, lanes))
    shifts = sorted(set(row_shifts + dot_shifts + [-offset for offset in offsets if offset]))
    ctx.EvalRotateKeyGen(keys.secretKey, shifts)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "keys.bin"
        assert ctx.SerializeEvalAutomorphismKey(str(path), fhe.BINARY, keys.secretKey.GetKeyTag())
        setup_bytes = path.stat().st_size + len(fhe.Serialize(ctx, fhe.BINARY))
    setup_ms = 1000 * (perf_counter() - start)
    samples = []
    gate = ctx.MakeCKKSPackedPlaintext((np.arange(capacity) % stride < lanes).astype(float).tolist())
    for idx in [0, 12345, rows - 1]:
        start = perf_counter()
        selectors, body_bytes = [], 0
        for first in range(0, rows, block):
            mask = np.zeros((block, lanes))
            if first <= idx < first + block:
                mask[idx - first] = 1
            ct = ctx.Encrypt(keys.publicKey, ctx.MakeCKKSPackedPlaintext(mask.ravel().tolist()))
            body = fhe.Serialize(ct, fhe.BINARY)
            body_bytes += len(body)
            selectors.append(fhe.DeserializeCiphertextString(body, fhe.BINARY))
        server = perf_counter()
        hidden = None
        for offset in offsets:
            subtotal = None
            for i, ct in enumerate(selectors):
                tile = normalized[i*block:(i+1)*block, offset:offset+lanes]
                term = ctx.EvalMult(ct, ctx.MakeCKKSPackedPlaintext(tile.ravel().tolist()))
                subtotal = term if subtotal is None else ctx.EvalAdd(subtotal, term)
            for shift in row_shifts:
                subtotal = ctx.EvalAdd(subtotal, ctx.EvalRotate(subtotal, shift))
            placed = ctx.EvalMult(subtotal, gate)
            if offset:
                placed = ctx.EvalRotate(placed, -offset)
            hidden = placed if hidden is None else ctx.EvalAdd(hidden, placed)
        project = perf_counter()
        outputs = []
        per_ct = capacity // stride
        for first in range(0, width, per_ct):
            w = np.zeros((per_ct, stride))
            chunk = weights[first:first+per_ct]
            w[:len(chunk), :width] = chunk
            ct = ctx.EvalMult(hidden, ctx.MakeCKKSPackedPlaintext(w.ravel().tolist()))
            for shift in dot_shifts:
                ct = ctx.EvalAdd(ct, ctx.EvalRotate(ct, shift))
            outputs.append(ct)
        server_end = perf_counter()
        values = []
        for ct in outputs:
            plaintext = ctx.Decrypt(keys.secretKey, ct)
            plaintext.SetLength(capacity)
            values.extend(plaintext.GetRealPackedValue()[::stride])
        vals = np.array(values[:width], dtype=np.float32)
        if not np.all(np.isfinite(vals)):
            raise ValueError("non-finite encrypted projection")
        raw = vals.view("<u4")
        rounded = ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16).astype("<u2")
        ref = expected[idx]
        samples.append(dict(id=idx, query_bytes=body_bytes, response_ciphertexts=len(outputs),
                            lookup_ms=1000*(project-server), projection_ms=1000*(server_end-project),
                            local_ms=1000*(perf_counter()-start),
                            bf16_mismatches=int(np.count_nonzero(rounded != (ref.view("<u4") >> 16))),
                            max_abs_error_before_rounding=float(np.max(np.abs(vals-ref)))))
        print(samples[-1], flush=True)
    return dict(gpu_table=gpu_table, ring=ctx.GetRingDimension(), slots=capacity, selector_ciphertexts=rows//block,
                session_bytes=setup_bytes, setup_ms=setup_ms, samples=samples)


@app.local_entrypoint()
def main(gpu_table: bool = False):
    import json
    print(json.dumps(run.remote(gpu_table), indent=2))
