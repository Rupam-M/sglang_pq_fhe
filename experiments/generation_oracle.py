"""Compile a public bounded greedy-generation table using the actual SGLang scheduler."""
from pathlib import Path
import modal
from projection_model import MODEL, REVISION

app = modal.App("sglang-pq-fhe-generation-oracle")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
image = (modal.Image.from_registry("lmsysorg/sglang:v0.5.6.post2-cu129-amd64-runtime")
         .add_local_python_source("projection_model"))


@app.function(image=image, gpu="RTX-PRO-6000", volumes={"/tables": volume}, timeout=1800)
def compile_table():
    import hashlib
    import json
    import time
    import numpy as np
    import sglang
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    folder = snapshot_download(MODEL, revision=REVISION)
    tk = AutoTokenizer.from_pretrained(folder)
    engine = sglang.Engine(model_path=folder, dtype="bfloat16", attention_backend="triton",
                           disable_cuda_graph=True, disable_radix_cache=True,
                           log_level="warning", mem_fraction_static=0.65)
    dest = Path("/tables") / REVISION
    dest.mkdir(exist_ok=True)
    options = dict(temperature=0, max_new_tokens=3, ignore_eos=True)
    def ids(row):
        return [item[1] for item in row["meta_info"]["output_token_logprobs"]]
    try:
        start = time.perf_counter()
        table = np.empty((49152, 3), dtype="<u2")
        for first in range(0, len(table), 128):
            group = [[i] for i in range(first, first + 128)]
            out = engine.generate(input_ids=group, sampling_params=options, return_logprob=True)
            tokens = np.asarray([ids(record) for record in out])
            assert tokens.shape == (128, 3) and tokens.min() >= 0 and tokens.max() < len(table)
            table[first:first+128] = tokens
            if first % 8192 == 0:
                print("Prepared rows through", first+128, flush=True)
        prep = time.perf_counter()-start
        fixtures = []
        for prompt in ("Hello", "The", "Paris", "Hello", "The", "Paris"):
            token_ids = tk.encode(prompt, add_special_tokens=False)
            if len(token_ids) != 1:
                continue
            t = time.perf_counter()
            output = engine.generate(input_ids=token_ids, sampling_params=options, return_logprob=True)
            result = ids(output)
            fixtures.append(dict(prompt=prompt, input_id=token_ids[0], token_ids=result,
                                 standalone_ms=(time.perf_counter()-t)*1000,
                                 table_matches=table[token_ids[0]].tolist()==result))
        assert len(fixtures) >= 4
        temp = dest / "greedy3.tmp"
        table.tofile(temp)
        temp.replace(dest / "greedy3.u16")
        meta = dict(model=MODEL, revision=REVISION, rows=len(table), width=3, fixtures=fixtures,
                    prep_seconds=prep, sha256=hashlib.sha256(table.tobytes()).hexdigest())
        (dest / "greedy3.json").write_text(json.dumps(meta))
        tk.save_pretrained(str(dest / "client_tokenizer"))
        volume.commit()
        return meta
    finally:
        engine.shutdown()


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(compile_table.remote(), indent=2))
