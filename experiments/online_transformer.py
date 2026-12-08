"""Two-dimensional causal transformer with encrypted KV state and client-side greedy decode."""
import json
import modal

app = modal.App("sglang-pq-fhe-online-transformer")
image = (modal.Image.from_registry("ubuntu:24.04", add_python="3.13")
         .apt_install("libgomp1", "libgfortran5")
         .pip_install("openfhe==1.6.1.1.24.4").env({"OMP_NUM_THREADS": "2"}))


@app.function(image=image, cpu=4, memory=16384, timeout=900)
def run():
    import math
    import time
    import openfhe as fhe

    params = fhe.CCParamsCKKSRNS()
    params.SetBatchSize(2)
    params.SetMultiplicativeDepth(21)
    params.SetScalingModSize(40)
    params.SetSecurityLevel(fhe.HEStd_128_classic)
    ctx = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        ctx.Enable(feature)
    keys = ctx.KeyGen()
    ctx.EvalMultKeyGen(keys.secretKey)
    ctx.EvalRotateKeyGen(keys.secretKey, [1])
    add, mul = ctx.EvalAdd, ctx.EvalMult
    swap = lambda x: ctx.EvalRotate(x, 1)
    pack = ctx.MakeCKKSPackedPlaintext
    embeddings = [[1., -1.], [-1., 1.]]

    def rms(x):
        square = mul(x, x)
        factor = add(mul(add(square, swap(square)), -0.25), 1.5)
        return mul(x, factor)

    def evaluate(x, cache):
        # Unit-RMS public embeddings allow fusion of the first normalization.
        pos = len(cache)
        angle = pos * 0.5
        rotated = add(mul(x, math.cos(angle)), mul(swap(x), pack([-math.sin(angle), math.sin(angle)])))
        q = mul(rotated, 0.125 / math.sqrt(2))
        cache.append((mul(rotated, 0.125), mul(x, 0.125)))
        weights, weighted = [], []
        for k, v in cache:
            product = mul(q, k)
            score = add(product, swap(product))
            weight = add(mul(score, add(mul(score, 0.5), 1.)), 1.)
            weights.append(weight)
            weighted.append(mul(weight, v))
        from functools import reduce
        mean = mul(reduce(add, weights), 1. / len(cache))
        attn = mul(reduce(add, weighted), add(mul(mean, -1.), 2.))
        h = add(x, mul(attn, 0.125 / len(cache)))
        z = mul(rms(h), 0.125)
        gelu = mul(z, add(mul(z, 0.3989422804), 0.5))
        return swap(rms(add(h, mul(gelu, 0.125))))

    def reference(tokens):
        x = embeddings[tokens[-1]]
        # RoPE preserves norms, and each embedding is a signed copy of the first.
        scores = [sum(a*b for a,b in zip(x, embeddings[t])) * math.cos((len(tokens)-1-i)*0.5)
                  * 0.125**2 / math.sqrt(2) for i,t in enumerate(tokens)]
        weights = [math.exp(s) for s in scores]
        h = [v + 0.125**2 * sum(w*embeddings[t][j] for t,w in zip(tokens,weights))/sum(weights)
             for j,v in enumerate(x)]
        def norm(vals):
            scale = math.sqrt(sum(v*v for v in vals)/2)
            return [v/scale for v in vals]
        z = [0.125*v for v in norm(h)]
        return norm([v+0.125*u*0.5*(1+math.erf(u/math.sqrt(2))) for v,u in zip(h,z)])[::-1]

    rows = []
    for prompt in ([0, 1], [1, 1]):
        cache, history = [], []
        pending = list(prompt)
        for step in range(4):
            token = pending.pop(0)
            history.append(token)
            x = ctx.Encrypt(keys.publicKey, pack(embeddings[token]))
            start = time.perf_counter()
            logits = evaluate(x, cache)
            ms = (time.perf_counter()-start)*1000
            clear = ctx.Decrypt(keys.secretKey, logits)
            clear.SetLength(2)
            values = clear.GetRealPackedValue()
            expected = reference(history)
            chosen = max(range(2), key=values.__getitem__)
            error = max(abs(a-b) for a,b in zip(values,expected))
            assert chosen == max(range(2), key=expected.__getitem__) and error < 0.01
            if not pending:
                pending.append(chosen)
            rows.append(dict(history=list(history), greedy=chosen, max_error=error, server_ms=ms))
    return dict(ring_dimension=ctx.GetRingDimension(), results=rows)


@app.local_entrypoint()
def main():
    from pathlib import Path
    data = json.dumps(run.remote(), indent=2)
    Path(__file__).with_name("results").joinpath("online_transformer.json").write_text(data+"\n")
    print(data)
