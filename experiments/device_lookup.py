"""Check a chosen encrypted arithmetic device against the bundle's public reference."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import struct

from sglang_pq_fhe.artifacts import DATA, native_path
from sglang_pq_fhe.bundle import read_bundle
from sglang_pq_fhe.client import Client
from sglang_pq_fhe.demo import local_server
from sglang_pq_fhe.protocol import PROTOCOL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--bundle", type=Path, default=DATA)
    parser.add_argument("--native")
    parser.add_argument("prompts", nargs="+")
    args = parser.parse_args()
    native = native_path(args.native)
    profile = read_bundle(args.bundle, verify_table=True)
    layout = struct.Struct("<HHH" if profile.protocol == PROTOCOL else "<III")
    table = profile.table.read_bytes()
    with local_server(native, args.bundle, args.device) as origin:
        with Client(origin, native, args.bundle / "client_tokenizer") as client:
            caps = client.request("GET", "/v1/fhe/capabilities")
            assert (
                caps["evaluation_device"] == args.device and caps["session_bytes"] == 0
            )
            results = []
            for prompt in args.prompts:
                idx = client.token_id(prompt)
                expected = list(layout.unpack_from(table, idx * layout.size))
                for j, token in enumerate(expected):
                    if token in profile.eos:
                        expected = expected[:j]
                        break
                start = perf_counter()
                actual = client.complete(prompt)["token_ids"]
                seconds = perf_counter() - start
                assert actual == expected
                results.append({"prompt": prompt, "ids": actual, "seconds": seconds})
    print(
        json.dumps(
            {
                "model": profile.model,
                "device": args.device,
                "selector_bytes": caps["query_bytes"],
                "evaluation_key_bytes": caps["session_bytes"],
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
