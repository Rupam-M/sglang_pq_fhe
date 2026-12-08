"""Return encrypted coefficient bits to CKKS and evaluate both attention terms."""

import json
from time import perf_counter

import numpy as np
from score_table import bf


def weighted_attention(f, sk_template, ct_template, client, work, folder, replies):
    slots = 256
    p = f.CCParamsCKKSRNS()
    p.SetSecurityLevel(f.HEStd_128_classic)
    p.SetScalingTechnique(f.FIXEDAUTO)
    p.SetScalingModSize(48)
    p.SetMultiplicativeDepth(23)
    p.SetBatchSize(slots)
    cc = f.GenCryptoContext(p)
    for feat in (f.PKE, f.KEYSWITCH, f.LEVELEDSHE, f.ADVANCEDSHE, f.SCHEMESWITCH):
        cc.Enable(feat)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    cc.EvalRotateKeyGen(keys.secretKey, [32, 64, 128])
    lwe = f.BinFHEContext()
    lwe.GenerateBinFHEContext(f.STD128, False, 29, 0, f.GINX, False)

    def read_template(obj, path):
        assert f.SerializeToFile(str(path), obj, f.JSON)
        try:
            return json.loads(path.read_text())
        finally:
            path.unlink()

    def data(obj):
        return obj["value0"]["ptr_wrapper"]["data"]

    def import_obj(payload, path, loader):
        path.write_text(json.dumps(payload))
        try:
            obj, ok = loader(str(path), f.JSON)
            assert ok
            return obj
        finally:
            path.unlink()

    # Client constructs an evaluation key into a fresh output CKKS key.
    sk_json = read_template(sk_template, client / "template.json")
    sk_field = data(sk_json)["s"]
    secret = np.fromfile(client / "secret.bin", dtype="<u8").astype(np.int64)
    assert len(secret) == 2048 and np.all((secret == 0) | (secret == 1))
    # Alternate public signs in BOTH secret and masks. This preserves the dot product.
    secret[1::2] *= -1
    sk_field["v"] = [int(x) % sk_field["m"]["v"] for x in secret]
    output_lwe = import_obj(sk_json, client / "return.json", f.DeserializeLWEPrivateKey)
    cc.EvalFHEWtoCKKSSetup(lwe, slots, 29)
    cc.EvalFHEWtoCKKSKeyGen(keys, output_lwe)

    template = read_template(ct_template, work / "ct.json")
    payload = data(template)
    q = 1 << 29
    payload["a"]["m"]["v"] = q
    payload["p"]["v"] = 4

    def import_bit(words):
        rounded = ((words + np.uint64(1 << 34)) >> 35) & (q - 1)
        mask = rounded[:-1].astype(np.int64)
        mask[1::2] = (-mask[1::2]) % q
        payload["a"]["v"] = mask.tolist()
        payload["b"]["v"] = int(rounded[-1])
        return import_obj(template, work / "ct.json", f.DeserializeLWECiphertext)

    tensors = np.array(
        [np.frombuffer(x, dtype="<u8").reshape(48, 2049) for x in replies]
    )
    values = []
    targets = []
    for i in range(3):
        with np.load(folder / f"{i}-attention.npz") as cap:
            values.append(np.repeat(cap["in2"].reshape(2, 3, 64), 3, axis=1))
            targets.append(cap["out"][1].reshape(9, 64))
    values = np.concatenate(values, axis=1)
    targets = np.concatenate(targets)

    def pack(x):
        return cc.MakeCKKSPackedPlaintext(x.ravel().tolist())

    # V is encrypted by the test client before score bits are consumed.
    encrypted_values = []
    for start in range(0, 64, 8):
        pair = []
        for v in values:
            block = np.zeros((8, 32))
            block[:, :27] = v[:, start : start + 8].T
            pair.append(cc.Encrypt(keys.publicKey, pack(block)))
        encrypted_values.append(pair)
    start = perf_counter()
    coefficients = [None, None]
    for group in range(6):
        # Pad each group to 32 heads so rotate-add preserves head identity.
        bits = [
            import_bit(tensors[min(h, 26), group * 8 + j])
            for j in range(8)
            for h in range(32)
        ]
        bits = cc.EvalFHEWtoCKKS(bits, slots, slots, 4, 0.0, 4.0)
        for _ in range(2):
            bits = cc.EvalMult(
                cc.EvalMult(bits, bits), cc.EvalAdd(cc.EvalMult(bits, -2.0), 3.0)
            )
        scales = np.tile(2.0 ** (np.arange(8) + 8 * (group % 3) - 23), (32, 1)).T
        partial = cc.EvalMult(bits, pack(scales))
        for shift in [32, 64, 128]:
            partial = cc.EvalAdd(partial, cc.EvalRotate(partial, shift))
        k = group // 3
        coefficients[k] = (
            partial if coefficients[k] is None else cc.EvalAdd(coefficients[k], partial)
        )
    outputs = [
        cc.EvalAdd(cc.EvalMult(x, coefficients[0]), cc.EvalMult(y, coefficients[1]))
        for x, y in encrypted_values
    ]
    seconds = perf_counter() - start
    # First decryption in the connected evaluation path: the final attention output.
    decoded = []
    for ct in outputs:
        pt = cc.Decrypt(keys.secretKey, ct)
        pt.SetLength(slots)
        decoded.append(np.array(pt.GetRealPackedValue()).reshape(8, 32)[:, :27].T)
    result = np.concatenate(decoded, axis=1)
    assert np.isfinite(result).all()
    rounded = bf(result)
    for i, chunk in enumerate(rounded.reshape(3, 9, 64)):
        np.save(folder / f"attention-roundtrip-{i}.npy", chunk)
    return {
        "return_and_weighted_sum_seconds": seconds,
        "ring_dimension": cc.GetRingDimension(),
        "bf16_mismatches": np.count_nonzero(
            (rounded != targets).reshape(3, -1), axis=1
        ).tolist(),
        "max_abs_error": float(np.max(abs(result - targets))),
    }
