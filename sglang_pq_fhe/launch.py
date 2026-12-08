"""Opt-in FHE routes on the pinned SGLang HTTP application."""
import argparse
import os
from pathlib import Path
import runpy
import sys


def main():
    if "--enable-fhe" not in sys.argv[1:]:
        runpy.run_module("sglang.launch_server", run_name="__main__")
        return
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--enable-fhe", action="store_true")
    parser.add_argument("--fhe-native", required=True)
    parser.add_argument("--fhe-table-dir", required=True)
    options, upstream = parser.parse_known_args()
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.entrypoints.http_server import app, launch_server
    from sglang.srt.utils import kill_process_tree
    from .protocol import MODEL, REVISION
    from .server import register

    args = prepare_server_args(upstream)
    if args.host not in ("localhost", "127.0.0.1", "::1") or args.grpc_mode or args.tokenizer_worker_num != 1:
        parser.error("the experimental FHE route requires loopback HTTP and one tokenizer worker")
    pinned_id = args.model_path == MODEL and args.revision == REVISION
    pinned_snapshot = Path(args.model_path).name == REVISION and Path(args.model_path).is_dir()
    if not (pinned_id or pinned_snapshot):
        parser.error("the FHE table requires the pinned SmolLM2-135M revision")
    register(app, str(Path(options.fhe_native).resolve()), options.fhe_table_dir)
    try:
        launch_server(args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
