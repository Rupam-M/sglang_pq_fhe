"""Write redistribution notices from the Linux worker's locked Rust dependency tree."""
import json
from pathlib import Path
import subprocess


def main():
    crate = Path(__file__).resolve().parents[1] / "experiments" / "seeded"
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--filter-platform", "x86_64-unknown-linux-gnu", "--format-version", "1"],
        cwd=crate))
    for package in sorted(metadata["packages"], key=lambda entry: entry["name"]):
        if package["source"] is None:
            continue
        root = Path(package["manifest_path"]).parent
        print(package["name"], package["version"], package["license"], package["repository"] or "")
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE")):
                print(path.read_text(errors="replace"))


if __name__ == "__main__":
    main()
