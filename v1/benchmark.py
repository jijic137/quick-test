"""通用并发压测引擎 — 消除重复代码。"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable

from http_client import RequestResult
from metrics import avg, percentiles, std, compute_stream_metrics

_lock = threading.Lock()


# ── 数据模型 ──────────────────────────────────────────────

@dataclass
class BenchmarkResult:
    """一次压测的完整汇总结果。"""

    name: str = ""
    passed: bool = False
    concurrency: int = 0
    total: int = 0
    ok: int = 0
    fail: int = 0
    elapsed: float = 0.0
    requests: list[RequestResult] = field(default_factory=list)

    # 聚合指标
    tps: float = 0.0  # 总 tokens / 墙上时间
    decode_tps: float = 0.0  # 输出 tokens / decode 时间
    prefill_tps: float = 0.0  # 输入 tokens / TTFT 时间
    avg_latency: float = 0.0
    success_rate: float = 0.0

    # 流式指标（compute_stream_metrics 自动填充）
    ttft: dict = field(default_factory=dict)
    tpot_ms: dict = field(default_factory=dict)
    decode_tps_stats: dict = field(default_factory=dict)
    itl_max_ms: dict = field(default_factory=dict)

    # 错误分布
    error_dist: dict[str, int] = field(default_factory=dict)
    errors_sample: list[str] = field(default_factory=list)


# ── 引擎 ──────────────────────────────────────────────────

def run_benchmark(
    name: str,
    worker_fn: Callable[[int], RequestResult],
    concurrency: int,
    total: int,
    max_workers: int = 500,
) -> BenchmarkResult:
    """通用并发压测执行器。

    Args:
        name: 测试名称
        worker_fn: 接收请求索引 _idx，返回 RequestResult
        concurrency: 并发数
        total: 总请求数
        max_workers: 线程池上限

    Returns:
        聚合后的 BenchmarkResult
    """
    stats: dict = {
        "ok": 0, "fail": 0,
        "total_ttft": 0.0, "total_latency": 0.0,
        "total_prompt": 0, "total_completion": 0, "total_tokens": 0,
    }
    all_results: list[RequestResult] = []
    errors: list[str] = []

    t_start = time.perf_counter()
    actual_workers = min(concurrency, max_workers)

    with ThreadPoolExecutor(max_workers=actual_workers) as pool:
        futures = [pool.submit(worker_fn, i) for i in range(total)]
        for f in as_completed(futures):
            r = f.result()
            all_results.append(r)
            with _lock:
                if r.ok:
                    stats["ok"] += 1
                    stats["total_ttft"] += r.ttft
                    stats["total_latency"] += r.latency
                    stats["total_prompt"] += r.prompt_tokens
                    stats["total_completion"] += r.completion_tokens
                    stats["total_tokens"] += r.total_tokens
                else:
                    stats["fail"] += 1
                    if r.error and len(errors) < 20:
                        errors.append(r.error)

    elapsed = time.perf_counter() - t_start

    # ── 聚合计算 ──
    n_ok = max(stats["ok"], 1)
    total_tok = stats["total_tokens"]
    total_prompt = stats["total_prompt"]
    total_completion = stats["total_completion"]
    total_decode_time = stats["total_latency"] - stats["total_ttft"]

    tps = round(total_tok / elapsed, 1) if elapsed > 0 else 0.0
    decode_tps = round(total_completion / total_decode_time, 1) if total_decode_time > 0 else 0.0
    prefill_tps = round(total_prompt / stats["total_ttft"], 1) if stats["total_ttft"] > 0 else 0.0
    avg_lat = round(stats["total_latency"] / n_ok, 3)
    success_rate = round(stats["ok"] / total * 100, 1) if total > 0 else 0.0

    # ── 流式指标 ──
    stream_m = compute_stream_metrics(all_results)

    # ── 错误分布 ──
    error_dist: dict[str, int] = defaultdict(int)
    for r in all_results:
        if not r.ok:
            error_dist[r.error_category] += 1

    return BenchmarkResult(
        name=name,
        passed=stats["ok"] > 0,
        concurrency=concurrency,
        total=total,
        ok=stats["ok"],
        fail=stats["fail"],
        elapsed=round(elapsed, 2),
        requests=all_results,
        tps=tps,
        decode_tps=decode_tps,
        prefill_tps=prefill_tps,
        avg_latency=avg_lat,
        success_rate=success_rate,
        ttft=stream_m["ttft"],
        tpot_ms=stream_m["tpot_ms"],
        decode_tps_stats=stream_m["decode_tps"],
        itl_max_ms=stream_m["itl_max_ms"],
        error_dist=dict(error_dist),
        errors_sample=errors[:5],
    )
