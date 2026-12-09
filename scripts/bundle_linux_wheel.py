"""Bundle the static native worker and its license notices into a Linux x86-64 wheel."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, help="pure Python project wheel")
    parser.add_argument("worker", type=Path, help="statically linked x86-64 Linux worker")
    parser.add_argument("notices", type=Path, help="license notices from the Rust build")
    args = parser.parse_args()
    header = args.worker.read_bytes()[:64]
    if header[:6] != b"\x7fELF\x02\x01" or header[18:20] != b"\x3e\x00":
        parser.error("expected a 64-bit little-endian x86-64 ELF worker")
    with TemporaryDirectory() as temporary:
        subprocess.run([sys.executable, "-m", "wheel", "unpack", str(args.wheel), "-d", temporary], check=True)
        root, = Path(temporary).iterdir()
        dist, = root.glob("*.dist-info")
        metadata = dist / "WHEEL"
        original = metadata.read_text()
        if "Tag: py3-none-any" not in original or "Root-Is-Purelib: true" not in original:
            parser.error("expected a pure py3-none-any wheel")
        metadata.write_text(original.replace("Tag: py3-none-any", "Tag: py3-none-linux_x86_64")
                            .replace("Root-Is-Purelib: true", "Root-Is-Purelib: false"))
        scripts = root / (dist.name.removesuffix(".dist-info") + ".data") / "scripts"
        scripts.mkdir(parents=True)
        native = shutil.copyfile(args.worker, scripts / "sglang-fhe-native")
        os.chmod(native, 0o755)
        licenses = dist / "licenses"
        licenses.mkdir(exist_ok=True)
        shutil.copyfile(args.notices, licenses / "NATIVE-NOTICES.txt")
        subprocess.run([sys.executable, "-m", "wheel", "pack", str(root), "-d", str(args.wheel.parent)], check=True)


if __name__ == "__main__":
    main()
