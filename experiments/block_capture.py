"""Capture real attention inputs, attention output and decoder block boundaries."""

from pathlib import Path

import modal
from projection_model import MODEL, REVISION

app = modal.App("sglang-pq-fhe-block-capture")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
image = modal.Image.from_registry(
    "lmsysorg/sglang:v0.5.6.post2-cu129-amd64-runtime"
).add_local_python_source("projection_model", "block_hooks")


@app.function(image=image, gpu="RTX-PRO-6000", volumes={"/tables": volume}, timeout=600)
def run():

    import numpy as np
    import sglang
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    dest = Path("/tables") / REVISION / "block"
    dest.mkdir(exist_ok=True)
    folder = snapshot_download(MODEL, revision=REVISION)
    with safe_open(folder + "/model.safetensors", framework="pt") as weights:
        embed = weights.get_slice("model.embed_tokens.weight")
        np.save(
            dest / "input_embeddings.npy",
            np.stack(
                [
                    [embed[t : t + 1].float().numpy()[0] for t in ids]
                    for ids in ([19556, 28], [808, 28], [12345, 49151])
                ]
            ),
        )
        np.savez(
            dest / "weights.npz",
            **{
                k.removeprefix("model.layers.0."): weights.get_tensor(k).float().numpy()
                for k in weights.keys()  # noqa: SIM118 (safe_open exposes keys())
                if k.startswith("model.layers.0.")
            },
        )
    modules = {
        "attention": "self_attn.attn",
        "output": "self_attn.o_proj",
        "mlp": "mlp",
        "block": "",
    }
    hooks = [
        {
            "target_modules": ["model.layers.0" + ("." + mod if mod else "")],
            "hook_factory": "block_hooks:capture",
            "config": {"name": name, "folder": str(dest)},
        }
        for name, mod in modules.items()
    ]
    e = sglang.Engine(
        model_path=folder,
        forward_hooks=hooks,
        dtype="bfloat16",
        attention_backend="triton",
        disable_cuda_graph=True,
        disable_radix_cache=True,
        log_level="warning",
    )
    try:
        reports = []
        for i, ids in enumerate(([19556, 28], [808, 28], [12345, 49151])):
            for name in modules:
                (dest / (name + ".npz")).unlink(missing_ok=True)
            e.generate(
                input_ids=ids, sampling_params={"temperature": 0, "max_new_tokens": 1}
            )
            record = {"tokens": ids}
            for name in modules:
                file = dest / (name + ".npz")
                with np.load(file) as data:
                    record[name] = {k: list(data[k].shape) for k in data.files}
                file.replace(dest / f"{i}-{name}.npz")
            reports.append(record)
        volume.commit()
        return {"model": MODEL, "revision": REVISION, "fixtures": reports}
    finally:
        e.shutdown()


@app.local_entrypoint()
def main():
    import json

    result = run.remote()
    Path(__file__).with_name("results").joinpath("block_capture.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)


@app.function(image=image, gpu="RTX-PRO-6000", volumes={"/tables": volume}, timeout=600)
def replay(mode):
    import tempfile

    import numpy as np
    import sglang
    from huggingface_hub import snapshot_download

    folder = snapshot_download(MODEL, revision=REVISION)
    dest = Path("/tables") / REVISION / "block"
    options = {"temperature": 0, "max_new_tokens": 3, "ignore_eos": True}
    with tempfile.TemporaryDirectory() as work:
        current = Path(work) / "replay.npy"
        hooks = [
            {
                "target_modules": [
                    "model.layers.0.mlp"
                    if mode == "mlp"
                    else "model.layers.0.self_attn.attn"
                ],
                "hook_factory": "block_hooks:replace_attention",
                "config": {"folder": work},
            }
        ]
        engine = sglang.Engine(
            model_path=folder,
            forward_hooks=hooks,
            dtype="bfloat16",
            attention_backend="triton",
            disable_cuda_graph=True,
            disable_radix_cache=True,
            log_level="warning",
        )
        try:
            results = []
            for i, ids in enumerate(([19556, 28], [808, 28], [12345, 49151])):
                if mode == "mlp":
                    if i:
                        continue
                    capture = dest / f"{i}-mlp.npz"
                    evaluated = dest / f"mlp-fhe-{i}.npy"
                else:
                    capture = dest / f"{i}-attention.npz"
                    evaluated = dest / f"attention-{mode}-{i}.npy"
                variants = [
                    ("captured", np.load(capture)["out"][1]),
                    ("encrypted", np.load(evaluated)),
                ]
                cases = {}
                for name, array in variants:
                    np.save(current, array)
                    reply = engine.generate(
                        input_ids=ids, sampling_params=options, return_logprob=True
                    )
                    cases[name] = [
                        x[1] for x in reply["meta_info"]["output_token_logprobs"]
                    ]
                results.append(
                    dict(
                        prompt=ids,
                        **cases,
                        match=cases["captured"] == cases["encrypted"],
                    )
                )
            return results
        finally:
            engine.shutdown()


@app.local_entrypoint()
def test_replay(
    degree: int = 127,
    assisted: bool = False,
    mlp: bool = False,
    bridge_span: int = 0,
    roundtrip: bool = False,
):
    import json

    mode = "mlp" if mlp else ("assisted" if assisted else f"degree{degree}")
    if bridge_span:
        if bridge_span not in (32, 64):
            raise ValueError("expected bridge span 32 or 64")
        mode = f"bridge{bridge_span}"
    if roundtrip:
        mode = "roundtrip"
    result = replay.remote(mode)
    Path(__file__).with_name("results").joinpath(
        f"block_replay_{mode}.json"
    ).write_text(json.dumps(result, indent=2) + "\n")
    print(result)
