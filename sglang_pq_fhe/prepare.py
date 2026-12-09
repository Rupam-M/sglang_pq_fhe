"""Compile a pinned SGLang text checkpoint into a portable encrypted lookup bundle."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .bundle import FORMAT
from .protocol import STEPS


def prepare(model, revision, destination, batch_size, engine_options):
    import numpy as np
    import sglang
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    if batch_size < 1 or not isinstance(engine_options, dict):
        raise ValueError(
            "expected a positive batch size and JSON object for engine options"
        )
    if {
        "model_path",
        "revision",
        "tokenizer_path",
        "skip_tokenizer_init",
        "lora_paths",
    } & engine_options.keys():
        raise ValueError("model and tokenizer must come from the specified checkpoint")
    folder = Path(snapshot_download(model, revision=revision))
    tk = AutoTokenizer.from_pretrained(folder, use_fast=True)
    if not tk.is_fast:
        raise ValueError("this backend requires a fast tokenizer")
    ids = sorted(set(tk.get_vocab().values()))
    rows = ids[-1] + 1 if ids else 0
    if not ids or ids[0] < 0 or rows > 1 << 20:
        raise ValueError("this backend supports token IDs from 0 through 1048575")
    eos = {tk.eos_token_id} if tk.eos_token_id is not None else set()
    for config in ("generation_config.json", "config.json"):
        if (folder / config).exists():
            value = json.loads((folder / config).read_text()).get("eos_token_id")
            if value is not None:
                eos.update(value if isinstance(value, list) else [value])
                break
    if any(type(i) is not int or not 0 <= i < rows for i in eos):
        raise ValueError("checkpoint EOS IDs are outside the tokenizer vocabulary")
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError(f"output already exists: {destination}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        tokenizer_dir = bundle / "client_tokenizer"
        tokenizer_dir.mkdir(parents=True)
        tk.backend_tokenizer.save(str(tokenizer_dir / "tokenizer.json"))
        table = np.zeros((rows, STEPS), dtype="<u4")
        engine = sglang.Engine(model_path=str(folder), **engine_options)
        try:
            for start in range(0, len(ids), batch_size):
                batch = ids[start : start + batch_size]
                replies = engine.generate(
                    input_ids=[[token] for token in batch],
                    sampling_params=dict(
                        temperature=0, max_new_tokens=STEPS, ignore_eos=True
                    ),
                    return_logprob=True,
                )
                if isinstance(replies, dict):
                    replies = [replies]
                outputs = np.asarray(
                    [
                        [item[1] for item in r["meta_info"]["output_token_logprobs"]]
                        for r in replies
                    ]
                )
                if (
                    outputs.shape != (len(batch), STEPS)
                    or outputs.min() < 0
                    or outputs.max() >= rows
                ):
                    raise ValueError(
                        "model returned tokens outside the supported tokenizer geometry"
                    )
                table[batch] = outputs
        finally:
            engine.shutdown()
        table_path = bundle / "greedy3.u32"
        table.tofile(table_path)
        manifest = dict(
            format=FORMAT,
            reference=dict(
                batch_size=batch_size,
                sglang_version=getattr(sglang, "__version__", "unknown"),
                deterministic=bool(
                    engine_options.get("enable_deterministic_inference", False)
                ),
            ),
            model=model,
            revision=folder.name,
            rows=rows,
            width=STEPS,
            eos_token_ids=sorted(eos),
            sha256=hashlib.sha256(table_path.read_bytes()).hexdigest(),
            tokenizer_sha256=hashlib.sha256(
                (tokenizer_dir / "tokenizer.json").read_bytes()
            ).hexdigest(),
        )
        (bundle / "greedy3.json").write_text(
            json.dumps(manifest, sort_keys=True) + "\n"
        )
        bundle.rename(destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--engine-options",
        default="{}",
        help="JSON keyword arguments passed to SGLang Engine",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                args.model,
                args.revision,
                args.output,
                args.batch_size,
                json.loads(args.engine_options),
            ),
            indent=2,
        )
    )
