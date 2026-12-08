"""Identify arithmetic differences between mathematical attention and SGLang's BF16 output."""

import json
from pathlib import Path

import modal
from projection_model import REVISION

app = modal.App("sglang-pq-fhe-block-rounding")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.2.6")
    .add_local_python_source("projection_model")
)


@app.function(image=image, volumes={"/tables": volume})
def compare():
    import numpy as np

    def bf(x):
        bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)

    rows = []
    for i in range(3):
        with np.load(
            Path("/tables") / REVISION / "block" / f"{i}-attention.npz"
        ) as data:
            q = data["in0"].reshape(2, 9, 64)[1]
            k, v = [
                np.repeat(data[key].reshape(2, 3, 64), 3, axis=1)
                for key in ("in1", "in2")
            ]
            target = data["out"][1].reshape(9, 64)
            scores = (q[None, :, :] * k).sum(axis=2) / 8
            numer = np.exp(scores - scores.max(axis=0))
            denom = numer.sum(axis=0)
            result = {}
            for name, weights in (("float", numer), ("bf16_numerator", bf(numer))):
                predicted = bf((weights[:, :, None] * v).sum(axis=0) / denom[:, None])
                result[name] = {
                    "mismatches": int(np.count_nonzero(predicted != target)),
                    "max_abs": float(np.max(abs(predicted - target))),
                }
            delta = scores[1] - scores[0]
            for bits in (12, 16, 20, 24):
                # Uniform signed score over [-32,32), rounded to nearest grid point.
                step = 64.0 / (1 << bits)
                index = np.clip(
                    np.rint(delta / step), -(1 << (bits - 1)), (1 << (bits - 1)) - 1
                )
                d = index * step
                exp_pair = np.exp(np.stack([-np.maximum(d, 0), np.minimum(d, 0)]))
                predicted = bf(
                    (bf(exp_pair)[:, :, None] * v).sum(axis=0)
                    / exp_pair.sum(axis=0)[:, None]
                )
                result[f"score_bits_{bits}"] = {
                    "mismatches": int(np.count_nonzero(predicted != target)),
                    "max_abs": float(np.max(abs(predicted - target))),
                }
            rows.append(result)
    return rows


@app.local_entrypoint()
def main():
    result = compare.remote()
    Path(__file__).with_name("results").joinpath("block_rounding.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)
