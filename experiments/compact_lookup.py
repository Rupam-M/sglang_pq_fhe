"""Benchmark a width-independent CKKS query for one token or a prompt."""
import random
import secrets
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import openfhe as fhe

from packed_lookup import binary16, next_power_of_two


def encode_query(context, public_key, indices, capacity, row_period, lanes):
    # Each coordinate group repeats the same private row choices.
    period = [float(lane < len(indices) and indices[lane] == row)
              for row in range(row_period) for lane in range(lanes)]
    mask = context.MakeCKKSPackedPlaintext(period * (capacity // len(period)))
    return context.Encrypt(public_key, mask)


def encode_table(context, table, capacity, lanes, row_period):
    # Diagonal k pairs coordinate c with the selector at row (c + k) mod period.
    width = len(table[0])
    tile_width = capacity // lanes
    tiles = []
    for first in range(0, width, tile_width):
        diagonals = []
        for k in range(row_period):
            slots = []
            for c in range(first, min(first + tile_width, width)):
                row = (c + k) % row_period
                value = table[row][c] if row < len(table) else 0.0
                slots.extend([value] * lanes)
            diagonals.append(context.MakeCKKSPackedPlaintext(slots))
        tiles.append(diagonals)
    return tiles


def evaluate(context, query, tiles, shifts):
    rotated = [query] + [context.EvalRotate(query, shift) for shift in shifts]
    results = []
    for diagonals in tiles:
        terms = (context.EvalMult(selector, diagonal)
                 for selector, diagonal in zip(rotated, diagonals, strict=True))
        result = next(terms)
        for term in terms:
            result = context.EvalAdd(result, term)
        results.append(result)
    return results


def benchmark(rows, width, tokens, trials=5, prepaid=False):
    if min(rows, width, tokens, trials) <= 0:
        raise ValueError("dimensions and trials must be positive")
    if prepaid and tokens != 1:
        raise ValueError("the one-use selector experiment supports single tokens")
    params = fhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(1)
    params.SetScalingModSize(50)
    params.SetSecurityLevel(fhe.HEStd_128_classic)
    context = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        context.Enable(feature)
    capacity = context.GetRingDimension() // 2
    lanes = next_power_of_two(tokens)
    row_period = next_power_of_two(rows)
    if row_period * lanes > capacity:
        raise ValueError("padded vocabulary and prompt must fit the query ciphertext")
    keys = context.KeyGen()
    shifts = [k * lanes for k in range(1, row_period)]
    rotation_bytes = 0
    if shifts:
        context.EvalRotateKeyGen(keys.secretKey, shifts)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rotations.bin"
            if not context.SerializeEvalAutomorphismKey(str(path), fhe.BINARY, keys.secretKey.GetKeyTag()):
                raise RuntimeError("could not serialize session rotation keys")
            rotation_bytes = path.stat().st_size
    rng = random.Random(42)
    table = [[binary16(rng.uniform(-1, 1)) for _ in range(width)] for _ in range(rows)]
    tiles = encode_table(context, table, capacity, lanes, row_period)
    server_times, total_times = [], []
    max_error = 0.0
    for i in range(trials + 1):
        indices = [((0, rows - 1, rows // 2)[i % 3] + t) % rows for t in range(tokens)]
        if prepaid:
            # Provision one independent pad and handle before the token is known.
            pad = secrets.randbelow(row_period)
            handle = secrets.token_bytes(16)
            cached = encode_query(context, keys.publicKey, [pad], capacity, row_period, lanes)
            pool = {handle: cached}
            prep_bytes = len(handle) + len(fhe.Serialize(cached, fhe.BINARY))
        start = perf_counter_ns()
        if prepaid:
            shift = (pad - indices[0]) % row_period
            shift_bytes = max(1, ((row_period - 1).bit_length() + 7) // 8)
            request = handle + shift.to_bytes(shift_bytes, "big")
        else:
            query = encode_query(context, keys.publicKey, indices, capacity, row_period, lanes)
        server_start = perf_counter_ns()
        if prepaid:
            query = pool.pop(request[:16])
            shift = int.from_bytes(request[16:], "big")
            if shift:
                query = context.EvalRotate(query, shift)
        outputs = evaluate(context, query, tiles, shifts)
        server_ms = (perf_counter_ns() - server_start) / 1e6
        decoded = []
        for tile, out in enumerate(outputs):
            count = min(capacity, width * lanes - tile * capacity)
            plain = context.Decrypt(keys.secretKey, out)
            plain.SetLength(count)
            decoded.extend(plain.GetRealPackedValue())
        total_ms = (perf_counter_ns() - start) / 1e6
        for t, index in enumerate(indices):
            for c, expected in enumerate(table[index]):
                actual = decoded[c * lanes + t]
                if binary16(actual) != expected:
                    raise AssertionError((i, t, c, actual, expected))
                max_error = max(max_error, abs(actual - expected))
        if i:
            server_times.append(server_ms)
            total_times.append(total_ms)
    query_bytes = len(request) if prepaid else len(fhe.Serialize(query, fhe.BINARY))
    return dict(rows=rows, width=width, tokens=tokens, trials=trials,
                prepaid_bytes_per_request=prep_bytes if prepaid else 0,
                query_bytes=query_bytes, bytes_per_token=query_bytes / tokens,
                response_bytes=sum(len(fhe.Serialize(out, fhe.BINARY)) for out in outputs),
                context_bytes=len(fhe.Serialize(context, fhe.BINARY)), rotation_key_bytes=rotation_bytes,
                median_server_ms=statistics.median(server_times), median_lookup_ms=statistics.median(total_times),
                max_absolute_error=max_error, fp16_mismatches=0)
