"""Exact additive-LWE table evaluation with device-side tiled matrix multiplication."""

import subprocess
from tempfile import TemporaryFile
import threading

from .protocol import PROTOCOL

TILE = 512
MODE = "seeded-linear-v1"


def query_bytes(rows):
    return rows * 8 + 16 * ((rows + TILE - 1) // TILE)


class LinearEvaluator:
    def __init__(self, binary, bundle, device):
        try:
            import numpy as np
            import torch
        except ImportError as exc:
            raise ValueError(
                "device evaluation requires the accelerator extra (NumPy and PyTorch)"
            ) from exc

        self.device = torch.device(device)
        # Check the arithmetic we need on the installed device provider.
        # Mixed nonuniform byte values expose reduced-precision accumulation.
        a = np.arange(16 * TILE, dtype=np.int64).reshape(16, TILE) % 15 + 1
        b = np.arange(TILE * 16, dtype=np.int64).reshape(TILE, 16) % 251 + 1
        def on_device(array):
            return torch.from_numpy(array.astype("float32")).to(self.device)
        actual = (on_device(a) @ on_device(b)).to(torch.int32)
        actual.add_(actual.clone())
        if not np.array_equal(actual.cpu().numpy(), 2 * (a @ b)):
            raise ValueError(f"{self.device} failed the encrypted arithmetic compatibility check")
        self.binary = binary
        self.rows = bundle.rows
        chunks = bundle.response_bytes // (8 * 2049 * 3)
        table = np.fromfile(
            bundle.table, dtype="<u2" if bundle.protocol == PROTOCOL else "<u4"
        ).reshape(self.rows, 3)
        digits = np.stack([(table >> (4 * i)) & 15 for i in range(chunks)], axis=-1)
        self.weights = torch.from_numpy(
            digits.reshape(self.rows, -1).T.copy().astype("float32")
        ).to(self.device)
        self.lock = threading.Lock()

    def close(self):
        pass  # Only public weights are shared across sessions.

    def evaluate(self, query):
        import numpy as np
        import torch

        if len(query) != query_bytes(self.rows):
            raise ValueError("invalid seeded selector size")
        with self.lock, TemporaryFile() as packed:
            packed.write(query)
            packed.seek(0)
            with subprocess.Popen(
                [self.binary, "linear-expand", str(self.rows)],
                stdin=packed,
                stdout=subprocess.PIPE,
            ) as proc:
                try:
                    return self._sum_tiles(torch, np, proc)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()

    def _sum_tiles(self, torch, np, proc):
        words = 2049
        result = np.zeros((self.weights.shape[0], words), dtype="<u8")
        acc = torch.zeros(
            (self.weights.shape[0], words * 8), device=self.device, dtype=torch.int32
        )
        for first in range(0, self.rows, TILE):
            count = min(TILE, self.rows - first)
            size = count * words * 8
            raw = proc.stdout.read(size)
            if len(raw) != size:
                raise RuntimeError("incomplete expanded selector")
            block = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).reshape(
                count, -1
            )
            block = block.to(device=self.device, dtype=torch.float32)
            # Products are integers; each nonnegative tile sum is below 2^21.
            partial = self.weights[:, first : first + count] @ block
            acc.add_(partial.to(torch.int32))
            if (first + count) % 16384 == 0 or first + count == self.rows:
                # Flush before signed int32 accumulation can overflow. Reassemble
                # byte limbs modulo 2^64, the native ciphertext modulus.
                limbs = acc.cpu().numpy().astype("<u8").reshape(len(result), words, 8)
                result += (limbs << (np.arange(8, dtype="uint64") * 8)).sum(
                    axis=2, dtype=np.uint64
                )
                acc.zero_()
        if proc.wait() != 0:
            raise RuntimeError("selector expansion failed")
        return result.tobytes()
