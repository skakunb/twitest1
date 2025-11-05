import os
import time
import json
import psutil
import requests
import statistics
import multiprocessing
from concurrent.futures import ThreadPoolExecutor, as_completed

API_URL_SINGLE = "http://localhost:8000/predict_one"
API_URL_BATCH = "http://localhost:8000/predict_batch"
REPORT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports", "performance_summary.json")
os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)

# ---------- helpers ----------
def run_single_request(text: str = "I love this!"):
    r = requests.post(API_URL_SINGLE, json={"text": text})
    return r.elapsed.total_seconds()

def run_batch_request(texts):
    r = requests.post(API_URL_BATCH, json={"texts": texts})
    return r.elapsed.total_seconds()

def measure_latency(n_requests=50, mode="single", batch_size=10):
    """Measure latency and throughput for single or batch mode."""
    latencies = []
    if mode == "single":
        for _ in range(n_requests):
            latencies.append(run_single_request())
    else:
        texts = ["I love this!", "This is terrible!", "It’s okay."] * batch_size
        for _ in range(n_requests):
            latencies.append(run_batch_request(texts))
    avg = statistics.mean(latencies)
    p95 = statistics.quantiles(latencies, n=100)[94]
    return avg, p95

def measure_parallel(n_requests=100, workers=8):
    """Send requests concurrently to measure throughput."""
    texts = ["I love this!", "This is terrible!", "It’s okay."] * (n_requests // 3)
    latencies = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_single_request, text) for text in texts]
        for f in as_completed(futures):
            try:
                latencies.append(f.result())
            except Exception:
                pass
    duration = time.time() - t0
    throughput = len(latencies) / duration
    return throughput, statistics.mean(latencies)

def set_cpu_affinity(cores):
    """Limit the process to specific CPU cores."""
    p = psutil.Process(os.getpid())
    available = psutil.cpu_count(logical=True)
    use_cores = list(range(min(cores, available)))
    try:
        p.cpu_affinity(use_cores)
    except AttributeError:
        pass  # not supported on all OS
    return use_cores

# ---------- main benchmark ----------
def benchmark_all():
    results = {}

    for cores in [1, 2, 4, 8]:
        use_cores = set_cpu_affinity(cores)
        print(f"\n=== Testing with {len(use_cores)} CPU cores ===")

        cpu_info = {
            "cpu_cores": len(use_cores),
            "cpu_percent_before": psutil.cpu_percent(interval=1),
            "ram_before_mb": psutil.virtual_memory().used / 1e6,
        }

        # --- Single request test ---
        avg, p95 = measure_latency(n_requests=30, mode="single")
        print(f"[Single]  Avg: {avg*1000:.1f} ms, p95: {p95*1000:.1f} ms")

        # --- Batch request test ---
        avg_b, p95_b = measure_latency(n_requests=10, mode="batch", batch_size=10)
        print(f"[Batch x10] Avg: {avg_b*1000:.1f} ms, p95: {p95_b*1000:.1f} ms")

        # --- Parallel load test ---
        throughput, mean_lat = measure_parallel(n_requests=100, workers=cores)
        print(f"[Parallel] Throughput: {throughput:.1f} req/s, mean latency: {mean_lat*1000:.1f} ms")

        mem_after = psutil.virtual_memory().used / 1e6
        cpu_info.update({
            "single_avg_ms": avg * 1000,
            "single_p95_ms": p95 * 1000,
            "batch_avg_ms": avg_b * 1000,
            "batch_p95_ms": p95_b * 1000,
            "parallel_throughput_rps": throughput,
            "parallel_mean_ms": mean_lat * 1000,
            "cpu_percent_after": psutil.cpu_percent(interval=1),
            "ram_after_mb": mem_after,
        })
        results[f"{cores}_cores"] = cpu_info

    with open(REPORT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Full benchmark results saved to {REPORT_PATH}")

# ---------- entry ----------
if __name__ == "__main__":
    benchmark_all()
