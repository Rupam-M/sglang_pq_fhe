"""Run the portable OpenFHE reference next to a plaintext GPU gather."""
import modal

app = modal.App("sglang-pq-fhe-lookup")
image = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.13")
         .apt_install("libgomp1", "libgfortran5")
         .pip_install("openfhe==1.6.1.1.24.4", "cupy-cuda12x==13.6.0")
         .env({"OMP_NUM_THREADS": "1"})
         .add_local_python_source("embedding_lookup", "packed_lookup", "compact_lookup", "overlap_lookup", "request_budget"))


@app.function(image=image, gpu="RTX-PRO-6000", cpu=2, timeout=180)
def measure():
    import statistics
    import cupy as cp
    from embedding_lookup import benchmark
    from packed_lookup import benchmark as packed_benchmark

    reports = []
    for rows, width in [(8, 16), (32, 64)]:
        report = benchmark(rows, width, 5)
        table = cp.arange(rows * width, dtype=cp.float32).reshape(rows, width)
        index = cp.asarray([rows - 1], dtype=cp.int32)
        samples = []
        for i in range(21):
            start, stop = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            row = cp.take(table, index, axis=0)
            stop.record()
            stop.synchronize()
            if i:
                samples.append(cp.cuda.get_elapsed_time(start, stop))
        assert row.get().tolist()[0] == list(range((rows - 1) * width, rows * width))
        report["median_plaintext_gpu_gather_ms"] = statistics.median(samples)
        reports.append(report)
    packed = [packed_benchmark(r, w, 5) for r, w in [(8, 16), (32, 64), (129, 63), (16, 4096)]]
    return {"packed_cpu": packed, "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "results": reports}


@app.function(image=image, cpu=2, timeout=180)
def measure_cpu():
    from embedding_lookup import benchmark
    from packed_lookup import benchmark as packed_benchmark

    return {
        "reference_cpu": [benchmark(r, w, 5) for r, w in [(8, 16), (32, 64)]],
        "packed_cpu": [packed_benchmark(r, w, 5) for r, w in [(8, 16), (32, 64), (129, 63), (16, 4096)]],
    }


@app.function(image=image, cpu=2, timeout=300)
def measure_compact():
    from compact_lookup import benchmark
    from packed_lookup import benchmark as baseline

    shapes = [(16, 64, 1), (16, 4096, 1), (16, 64, 16), (16, 4096, 16), (13, 65, 3)]
    return {
        "baseline": [baseline(16, width, 5) for width in (64, 4096)],
        "compact": [benchmark(*shape) for shape in shapes],
        "prepaid": [benchmark(16, width, 1, prepaid=True) for width in (64, 4096)],
    }


@app.function(image=image, cpu=2, timeout=300)
def measure_overlap():
    from overlap_lookup import benchmark
    return benchmark()


@app.function(image=image, cpu=2, timeout=300)
def measure_request_budget():
    from request_budget import benchmark
    return [benchmark(strategy) for strategy in ("direct", "powers", "unit", "client")]


@app.local_entrypoint()
def main(cpu_only: bool = False, compact: bool = False, overlap: bool = False, budget: bool = False):
    import json
    if budget:
        result = measure_request_budget.remote()
    elif overlap:
        result = measure_overlap.remote()
    elif compact:
        result = measure_compact.remote()
    else:
        result = measure_cpu.remote() if cpu_only else measure.remote()
    print(json.dumps(result, indent=2))
