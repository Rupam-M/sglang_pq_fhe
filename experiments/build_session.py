from pathlib import Path
import modal

app = modal.App("sglang-pq-fhe-session-build")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
image = (modal.Image.from_registry("rust:1.91-bookworm", add_python="3.13")
         .add_local_dir(Path(__file__).parent / "seeded", "/bench", copy=True)
         .run_commands("cd /bench && RUSTFLAGS='-C target-feature=+crt-static' cargo build --target x86_64-unknown-linux-gnu --release --bin session"))


@app.function(image=image, volumes={"/tables": volume})
def build(score: bool = False, bridge: bool = False, model: bool = False):
    import shutil
    target = Path("/tables/native") / ("bridge-v1" if bridge else ("score-v1" if score else "session-v1"))
    if model:
        target = Path("/tables/native/model-v2")
    target.parent.mkdir(exist_ok=True)
    shutil.copy2("/bench/target/x86_64-unknown-linux-gnu/release/session", target)
    volume.commit()


@app.local_entrypoint()
def main(score: bool = False, bridge: bool = False, model: bool = False):
    build.remote(score, bridge, model)
