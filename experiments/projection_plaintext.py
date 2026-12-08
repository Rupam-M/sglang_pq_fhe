"""Plain SGLang one-token control on the requested GPU."""
from pathlib import Path
import modal

app = modal.App("sglang-pq-fhe-projection-control")
image = modal.Image.from_registry("lmsysorg/sglang:v0.5.6.post2-cu129-amd64-runtime").add_local_python_source("projection_model")
model = "HuggingFaceTB/SmolLM2-135M"
revision = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


@app.function(image=image, gpu="RTX-PRO-6000", timeout=600,
              volumes={"/tables": modal.Volume.from_name("sglang-pq-fhe-public-projection")})
def control(capture: bool = False, build_table: bool = False):
    import numpy as np
    from tempfile import TemporaryDirectory
    import platform
    from time import perf_counter
    import sglang
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    folder = snapshot_download(model, revision=revision)
    with safe_open(folder + "/model.safetensors", framework="pt", device="cuda:0") as weights:
        emb = weights.get_tensor("model.embed_tokens.weight")
        scale = weights.get_tensor("model.layers.0.input_layernorm.weight")
        q = weights.get_tensor("model.layers.0.self_attn.q_proj.weight")
    projection = []
    for idx in [0, 12345, 49151] * 3:
        torch.cuda.synchronize()
        start = perf_counter()
        row = emb[idx].float()
        norm = ((row * torch.rsqrt(row.square().mean() + 1e-5)).to(torch.bfloat16) * scale)
        projected = torch.nn.functional.linear(norm, q)
        torch.cuda.synchronize()
        projection.append({"id": idx, "ms": (perf_counter() - start) * 1000,
                           "first_four": projected[:4].tolist()})
    del emb, q, scale
    workspace = TemporaryDirectory()
    dest = Path("/tables") / revision
    hooks = []
    if capture:
        gpu_table = np.memmap(Path("/tables") / revision / "gpu_query.bf16",
                              mode="r", dtype="<u2", shape=(49152, 576))
        hooks = [
            dict(target_modules=["model.embed_tokens"], hook_factory="projection_model:capture_token"),
            dict(target_modules=["model.layers.0.self_attn.qkv_proj"], hook_factory="projection_model:capture_q",
                 config={"folder": workspace.name}),
        ]
        if build_table:
            hooks.append(dict(target_modules=["model"], hook_factory="projection_model:build_engine_table",
                              config={"destination": str(dest)}))
    engine = sglang.Engine(forward_hooks=hooks, model_path=folder, dtype="bfloat16", attention_backend="triton",
                           disable_cuda_graph=True, disable_radix_cache=True, log_level="warning")
    records = []
    try:
        for idx in [0, 12345, 49151] * 3:
            if capture:
                capture_file = Path(workspace.name) / f"{idx}.bits"
                capture_file.unlink(missing_ok=True)
            start = perf_counter()
            out = engine.generate(input_ids=[idx], sampling_params={"temperature": 0, "max_new_tokens": 1})
            records.append({"id": idx, "ms": (perf_counter() - start) * 1000, "text": out["text"]})
            if capture:
                words = np.fromfile(capture_file, dtype="<u2")
                assert words.shape == (576,)
                records[-1]["kernel_mismatches"] = int(np.count_nonzero(words != gpu_table[idx]))
                if build_table:
                    ref = np.memmap(dest / "engine_query.bf16", mode="r", dtype="<u2", shape=(49152, 576))
                    records[-1]["engine_table_mismatches"] = int(np.count_nonzero(words != ref[idx]))
                    records[-1]["observed_first_four_bits"] = words[:4].tolist()
        if build_table:
            modal.Volume.from_name("sglang-pq-fhe-public-projection").commit()
    finally:
        engine.shutdown()
        workspace.cleanup()
    return dict(model=model, revision=revision, gpu=torch.cuda.get_device_name(),
                python=platform.python_version(), projection=projection, full_generation=records)


@app.function(image=image, gpu="RTX-PRO-6000", timeout=360,
              volumes={"/tables": modal.Volume.from_name("sglang-pq-fhe-public-projection")})
def kernel_reference():
    import numpy as np
    import torch
    from time import perf_counter
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from sgl_kernel import rmsnorm

    model_file = hf_hub_download(model, "model.safetensors", revision=revision)
    dest = Path("/tables") / revision
    with safe_open(model_file, framework="pt", device="cuda:0") as weights:
        emb = weights.get_tensor("model.embed_tokens.weight")
        norm = weights.get_tensor("model.layers.0.input_layernorm.weight")
        qkv = torch.cat([weights.get_tensor(f"model.layers.0.self_attn.{name}_proj.weight")
                         for name in ("q", "k", "v")])
    rows, width = emb.shape
    old = np.memmap(dest / "query.bf16", mode="r", dtype="<u2", shape=(rows, width))
    projected = torch.empty_like(emb)
    normalized = torch.empty_like(emb)
    start = perf_counter()
    for idx in range(rows):
        x = rmsnorm(emb[idx:idx+1], norm, 1e-5)
        normalized[idx] = x[0]
        projected[idx] = torch.nn.functional.linear(x, qkv)[0, :width]
    result = projected.view(torch.uint16).cpu().numpy()
    elapsed = perf_counter() - start
    result.tofile(dest / "gpu_query.bf16")
    normalized.view(torch.uint16).cpu().numpy().tofile(dest / "gpu_normalized.bf16")
    modal.Volume.from_name("sglang-pq-fhe-public-projection").commit()
    return dict(rows=rows, width=width, precompute_seconds=elapsed,
                gpu=torch.cuda.get_device_name(), cpu_reference_mismatches=int(np.count_nonzero(result != old)),
                tested_rows=[dict(id=i, cpu_mismatches=int(np.count_nonzero(result[i] != old[i])),
                                  first_four=projected[i,:4].tolist()) for i in (0,12345,49151)])


@app.local_entrypoint()
def main(kernel: bool = False, capture: bool = False, build_table: bool = False):
    import json
    call = kernel_reference.spawn() if kernel else control.spawn(capture or build_table, build_table)
    try:
        print(json.dumps(call.get(timeout=420), indent=2))
    except TimeoutError:
        call.cancel()
        raise
