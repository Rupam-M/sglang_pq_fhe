"""Prepare the public RMSNorm and first Q projection for all SmolLM2 token rows."""
import json
from pathlib import Path
from time import perf_counter

MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def prepare(destination):
    import numpy as np
    from huggingface_hub import hf_hub_download

    def bits(x):
        u = np.asarray(x, dtype="<f4").view("<u4")
        return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype("<u2")

    def floats(x):
        return (x.astype("<u4") << 16).view("<f4")

    path = hf_hub_download(MODEL, "model.safetensors", revision=REVISION)
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))

    def weight(name):
        rec = header[name]
        assert rec["dtype"] == "BF16", rec
        return floats(np.memmap(path, dtype="<u2", mode="r", offset=8+size+rec["data_offsets"][0],
                                shape=tuple(rec["shape"])))

    emb = weight("model.embed_tokens.weight")
    scale = weight("model.layers.0.input_layernorm.weight")
    q = weight("model.layers.0.self_attn.q_proj.weight")
    rows, width = emb.shape
    assert (rows, width) == (49152, 576) and q.shape == (width, width)
    start = perf_counter()
    out_path = Path(destination) / "query.bf16"
    bits(q).tofile(Path(destination) / "q_weights.bf16")
    with out_path.open("wb") as f, (Path(destination) / "normalized.bf16").open("wb") as normalized_file:
        for block in np.array_split(emb, rows // 512):
            norm = floats(bits(block / np.sqrt(np.mean(block * block, axis=1, keepdims=True) + 1e-5)))
            norm = floats(bits(norm * scale))
            bits(norm).tofile(normalized_file)
            bits(norm @ q.T).tofile(f)
    table = np.memmap(out_path, mode="r", dtype="<u2", shape=(rows, width))
    refs = []
    for idx in (0, 12345, 49151):
        x = emb[idx]
        norm = floats(bits(x / np.sqrt(np.mean(x*x) + np.float32(1e-5))))
        norm = floats(bits(norm * scale))
        start_ref = perf_counter()
        row = bits(q @ norm)
        refs.append(dict(id=idx, reference_matvec_ms=1000*(perf_counter()-start_ref),
                         separately_computed_mismatches=int(np.count_nonzero(row != table[idx])),
                         first_four=floats(table[idx,:4]).tolist()))
    return dict(model=MODEL, revision=REVISION, rows=rows, width=width,
                bytes=out_path.stat().st_size, prep_seconds=perf_counter()-start, checks=refs)


# Hooks share state only inside the single-rank accuracy fixture process.
_active_id = None


def capture_token(config):
    def hook(module, inputs, output):
        global _active_id
        _active_id = inputs[0].item() if inputs[0].numel() == 1 else None
    return hook


def capture_q(config):
    """Save Q by the actual token seen by the embedding hook."""
    import torch
    folder = Path(config["folder"])
    def hook(module, inputs, output):
        tensor = output[0] if isinstance(output, tuple) else output
        if _active_id in (0, 12345, 49151) and tensor.shape[0] == 1:
            tensor[0, :576].contiguous().view(torch.uint16).cpu().numpy().tofile(folder / f"{_active_id}.bits")
    return hook


def build_engine_table(config):
    """Use live batch-one embedding, normalization, and QKV modules without firing their hooks."""
    import torch
    destination = Path(config["destination"])
    done = False
    def hook(module, inputs, output):
        nonlocal done
        if done:
            return
        done = True
        layer = module.layers[0]
        ids = torch.arange(49152, device="cuda")
        projected = torch.empty((49152, 576), device="cuda", dtype=torch.bfloat16)
        normalized = torch.empty_like(projected)
        for idx in range(len(ids)):
            emb = module.embed_tokens.forward(ids[idx:idx+1])
            x = layer.input_layernorm.forward(emb)
            qkv, _ = layer.self_attn.qkv_proj.forward(x)
            projected[idx] = qkv[0, :576]
            normalized[idx] = x[0]
        projected.view(torch.uint16).cpu().numpy().tofile(destination / "engine_query.bf16")
        normalized.view(torch.uint16).cpu().numpy().tofile(destination / "engine_normalized.bf16")
    return hook
