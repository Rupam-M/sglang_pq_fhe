"""Public encoding of the two-token BF16 attention coefficient table."""

import numpy as np


def bf(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def coefficient_table(span=64.0):
    domain = 1 << 20
    amplitude = 1 << 23
    score = (np.arange(domain) - domain // 2) * (span / domain)
    exps = np.exp(np.stack([-np.maximum(score, 0), np.minimum(score, 0)]))
    coefficients = np.rint(bf(exps) / exps.sum(axis=0) * amplitude).astype(np.uint64)
    packed = coefficients[0] | (coefficients[1] << 24)
    table = np.column_stack([(packed >> shift).astype("<u2") for shift in (0, 16, 32)])
    return table
