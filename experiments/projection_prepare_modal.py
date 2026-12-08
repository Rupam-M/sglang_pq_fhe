import modal
from projection_model import REVISION

app = modal.App("sglang-pq-fhe-projection-table")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.2.6", "huggingface_hub==0.34.4")
         .env({"HF_HUB_DISABLE_XET": "1", "OPENBLAS_NUM_THREADS": "2"})
         .add_local_python_source("projection_model"))


@app.function(image=image, volumes={"/tables": volume}, cpu=2, memory=2048, timeout=300)
def run():
    from pathlib import Path
    from projection_model import prepare
    dest = Path("/tables") / REVISION
    dest.mkdir(exist_ok=True)
    result = prepare(dest)
    volume.commit()
    return result


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(run.remote(), indent=2))
