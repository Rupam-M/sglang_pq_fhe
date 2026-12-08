"""One encrypted selector per row, with one embedding coordinate per CKKS slot."""

import argparse
import json
import random
import statistics
from time import perf_counter_ns

import openfhe as fhe


def elapsed_ms(start):
    return (perf_counter_ns() - start) / 1e6


def lookup(context, encrypted_selectors, encoded_table):
    """Server-side full scan. Inputs contain neither a row index nor a secret key."""
    result = None
    for selector, row in zip(encrypted_selectors, encoded_table, strict=True):
        term = context.EvalMult(selector, row)
        result = term if result is None else context.EvalAdd(result, term)
    return result


def benchmark(rows, width, trials):
    if min(rows, width, trials) < 1:
        raise ValueError("rows, width and trials must be positive")
    params = fhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(1)
    params.SetScalingModSize(50)
    params.SetSecurityLevel(fhe.HEStd_128_classic)
    context = fhe.GenCryptoContext(params)
    if width > context.GetRingDimension() // 2:
        raise ValueError("embedding exceeds the reference implementation's single ciphertext capacity")
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        context.Enable(feature)
    keys = context.KeyGen()
    rng = random.Random(42)
    table = [[rng.uniform(-1, 1) for _ in range(width)] for _ in range(rows)]
    encoded = [context.MakeCKKSPackedPlaintext(row) for row in table]
    masks = [context.MakeCKKSPackedPlaintext([float(bit)] * width) for bit in (0, 1)]
    times = []
    errors = []
    for i in range(trials + 1):
        index = (0, rows - 1, rows // 2)[i % 3]
        start = perf_counter_ns()
        selectors = [context.Encrypt(keys.publicKey, masks[r == index]) for r in range(rows)]
        evaluated = perf_counter_ns()
        result = lookup(context, selectors, encoded)
        server_ms = elapsed_ms(evaluated)
        plaintext = context.Decrypt(keys.secretKey, result)
        plaintext.SetLength(width)
        values = plaintext.GetRealPackedValue()
        total_ms = elapsed_ms(start)
        error = max(abs(a - b) for a, b in zip(values, table[index], strict=True))
        if not error <= 1e-6:
            raise AssertionError(f"lookup error {error} exceeds 1e-6")
        if i:
            times.append((server_ms, total_ms))
            errors.append(error)
    return dict(rows=rows, width=width, trials=trials, ring_dimension=context.GetRingDimension(),
                ciphertexts_per_query=rows, max_absolute_error=max(errors),
                median_cpu_evaluate_ms=statistics.median(t[0] for t in times),
                median_in_process_ms=statistics.median(t[1] for t in times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--trials", type=int, default=5)
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2))
