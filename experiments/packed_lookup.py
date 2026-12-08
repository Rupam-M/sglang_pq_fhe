"""Pack a block of selector rows into CKKS slots and reduce across rows."""
import argparse
import json
import random
import statistics
import struct
from time import perf_counter_ns

import openfhe as fhe


def binary16(value):
    return struct.unpack("e", struct.pack("e", value))[0]


def next_power_of_two(value):
    return 1 << (value - 1).bit_length()


def lookup(context, selectors, blocks, rotations):
    total = None
    for selector, block in zip(selectors, blocks, strict=True):
        product = context.EvalMult(selector, block)
        total = product if total is None else context.EvalAdd(total, product)
    for shift in rotations:
        total = context.EvalAdd(total, context.EvalRotate(total, shift))
    return total


def benchmark(rows, width, trials):
    if min(rows, width, trials) < 1:
        raise ValueError("rows, width and trials must be positive")
    params = fhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(1)
    params.SetScalingModSize(50)
    params.SetSecurityLevel(fhe.HEStd_128_classic)
    context = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        context.Enable(feature)
    keys = context.KeyGen()
    stride = next_power_of_two(width)
    capacity = context.GetRingDimension() // 2
    if stride > capacity:
        raise ValueError("row exceeds ciphertext capacity")
    block_rows = min(next_power_of_two(rows), capacity // stride)
    shifts = [stride << bit for bit in range(block_rows.bit_length() - 1)]
    if shifts:
        context.EvalRotateKeyGen(keys.secretKey, shifts)

    rng = random.Random(42)
    table = [[binary16(rng.uniform(-1, 1)) for _ in range(width)] for _ in range(rows)]
    blocks = []
    for first in range(0, rows, block_rows):
        slots = [0.0] * (block_rows * stride)
        for r, row in enumerate(table[first:first + block_rows]):
            slots[r * stride:r * stride + width] = row
        blocks.append(context.MakeCKKSPackedPlaintext(slots))

    samples, errors, server_times = [], [], []
    for trial in range(trials + 1):
        index = (0, rows - 1, rows // 2)[trial % 3]
        start = perf_counter_ns()
        selectors = []
        for b in range(len(blocks)):
            slots = [0.0] * (block_rows * stride)
            offset = index - b * block_rows
            if 0 <= offset < block_rows:
                slots[offset * stride:offset * stride + width] = [1.0] * width
            selectors.append(context.Encrypt(keys.publicKey, context.MakeCKKSPackedPlaintext(slots)))
        server_start = perf_counter_ns()
        result = lookup(context, selectors, blocks, shifts)
        server_ms = (perf_counter_ns() - server_start) / 1e6
        output = context.Decrypt(keys.secretKey, result)
        output.SetLength(width)
        values = output.GetRealPackedValue()
        ms = (perf_counter_ns() - start) / 1e6
        pairs = list(zip(values, table[index], strict=True))
        max_error = max(abs(a - b) for a, b in pairs)
        if any(binary16(a) != b for a, b in pairs):
            raise AssertionError(f"binary16 mismatch for row {index}, max error {max_error}")
        if trial:
            samples.append(ms)
            errors.append(max_error)
            server_times.append(server_ms)
    return dict(rows=rows, width=width, trials=trials, block_rows=block_rows,
                ciphertexts_per_query=len(blocks), rotations=len(shifts),
                binary16_mismatches=0, max_absolute_error=max(errors),
                query_bytes=sum(len(fhe.Serialize(ct, fhe.BINARY)) for ct in selectors),
                response_bytes=len(fhe.Serialize(result, fhe.BINARY)),
                median_cpu_evaluate_ms=statistics.median(server_times),
                median_in_process_ms=statistics.median(samples), worst_in_process_ms=max(samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=33)
    parser.add_argument("--width", type=int, default=63)
    parser.add_argument("--trials", type=int, default=5)
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2))
