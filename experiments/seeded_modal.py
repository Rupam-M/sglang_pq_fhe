"""Build and run the TFHE-rs seeded ciphertext experiment on a CPU."""
from pathlib import Path
import subprocess

import modal

app = modal.App("sglang-pq-fhe-seeded")
image = (modal.Image.from_registry("rust:1.91-bookworm", add_python="3.13")
         .add_local_dir(Path(__file__).parent / "seeded", "/bench", copy=True)
         .run_commands("cd /bench && cargo build --release"))


@app.function(image=image, cpu=2, timeout=180)
def measure():
    return subprocess.check_output(["/bench/target/release/seeded-lookup"], text=True)


@app.local_entrypoint()
def main():
    print(measure.remote())
