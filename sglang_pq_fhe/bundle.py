"""Validate the model, tokenizer and lookup geometry shared by client and evaluator."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .protocol import MODEL, PROTOCOL, REVISION, ROWS, STEPS

FORMAT = "open-ai-fhe.greedy-table.v2"


@dataclass(frozen=True)
class Bundle:
    model: str
    revision: str
    rows: int
    protocol: str
    eos: frozenset
    fingerprint: str
    tokenizer_sha256: str
    table: Path

    @property
    def response_bytes(self):
        bits = max(11, (self.rows - 1).bit_length())
        return STEPS * ((bits + 3) // 4) * 2049 * 8

    def native_args(self, command):
        return [command] if self.protocol == PROTOCOL else [command + "-model"]

    def native_tail(self):
        return [] if self.protocol == PROTOCOL else [str(self.rows)]


def read_bundle(directory, verify_table=False):
    directory = Path(directory)
    meta = json.loads((directory / "greedy3.json").read_text())
    model, rev, rows = meta["model"], meta["revision"], meta["rows"]
    if (
        not model
        or not rev
        or type(rows) is not int
        or not 1 <= rows <= (1 << 20)
        or meta["width"] != STEPS
    ):
        raise ValueError("invalid model bundle geometry")
    protocol = meta.get("format", PROTOCOL)
    if protocol == PROTOCOL and (model, rev, rows) == (MODEL, REVISION, ROWS):
        tokenizer_hash = (
            "7d27c493c729a66ecefc837280b05d948b1ed50d130eebdbf911b1b36cf38ed7"
        )
        eos = [0]
        stride = 2
    elif protocol == FORMAT:
        tokenizer_hash = meta["tokenizer_sha256"]
        tokenizer = directory / "client_tokenizer" / "tokenizer.json"
        if (
            hashlib.sha256(tokenizer.read_bytes()).hexdigest()
            != meta["tokenizer_sha256"]
        ):
            raise ValueError("tokenizer checksum mismatch")
        eos = meta["eos_token_ids"]
        if not isinstance(eos, list) or any(
            type(i) is not int or not 0 <= i < rows for i in eos
        ):
            raise ValueError("invalid EOS token IDs")
        stride = 4
    else:
        raise ValueError("unknown model bundle format")
    table = directory / ("greedy3.u16" if stride == 2 else "greedy3.u32")
    if verify_table and (
        table.stat().st_size != rows * STEPS * stride
        or hashlib.sha256(table.read_bytes()).hexdigest() != meta["sha256"]
    ):
        raise ValueError("invalid generation table")
    fingerprint = hashlib.sha256(
        json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return Bundle(
        model, rev, rows, protocol, frozenset(eos), fingerprint, tokenizer_hash, table
    )
