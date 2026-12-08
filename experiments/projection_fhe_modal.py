"""Execute private full-vocabulary selection using the public checkpoint-derived table."""
from pathlib import Path
import subprocess
import modal
from projection_model import REVISION

app = modal.App("sglang-pq-fhe-private-projection")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
image = (modal.Image.from_registry("rust:1.91-bookworm", add_python="3.13")
         .add_local_dir(Path(__file__).parent / "seeded", "/bench", copy=True)
         .run_commands("cd /bench && cargo build --release --bin projection")
         .add_local_python_source("projection_model"))


@app.function(image=image, cpu=4, memory=8192, timeout=1200, volumes={"/tables": volume})
def evaluate(width: int, bits: int, gpu_table: bool, engine_table: bool):
    filename = "gpu_query.bf16" if gpu_table else "query.bf16"
    if engine_table:
        filename = "engine_query.bf16"
    return subprocess.check_output(["/bench/target/release/projection",
                                    f"/tables/{REVISION}/{filename}", str(width)] + ([str(bits)] if bits else []), text=True)


@app.local_entrypoint()
def main(width: int = 4, bits: int = 0, gpu_table: bool = False, engine_table: bool = False):
    print(evaluate.remote(width, bits, gpu_table, engine_table))
