"""Compare the visible greedy continuations of two builds of the same checkpoint."""

import argparse
import json
from pathlib import Path
import struct

from tokenizers import Tokenizer

from sglang_pq_fhe.bundle import read_bundle
from sglang_pq_fhe.protocol import PROTOCOL


def compare(first, second):
    left = read_bundle(first, verify_table=True)
    right = read_bundle(second, verify_table=True)
    for field in ("model", "revision", "rows", "eos", "tokenizer_sha256"):
        if getattr(left, field) != getattr(right, field):
            raise ValueError(f"incompatible {field}")
    tokenizer = Tokenizer.from_file(str(first / "client_tokenizer" / "tokenizer.json"))
    ids = sorted(set(tokenizer.get_vocab().values()))

    def continuations(bundle):
        layout = struct.Struct("<3H" if bundle.protocol == PROTOCOL else "<3I")
        data = bundle.table.read_bytes()
        for token in ids:
            row = layout.unpack_from(data, token * layout.size)
            end = next((i for i, t in enumerate(row) if t in bundle.eos), len(row))
            yield row[:end]

    first_difference = [0, 0, 0]
    for a, b in zip(continuations(left), continuations(right)):
        if a != b:
            i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                     min(len(a), len(b)))
            first_difference[i] += 1
    return {
        "model": left.model,
        "revision": left.revision,
        "left_bundle": left.fingerprint,
        "right_bundle": right.fingerprint,
        "input_token_ids_compared": len(ids),
        "identical_continuations": len(ids) - sum(first_difference),
        "first_difference_by_output_position": first_difference,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second), indent=2))
