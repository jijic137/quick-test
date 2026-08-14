"""纯统计函数 — 无副作用，可独立测试。"""

from __future__ import annotations


def percentiles(data: list[float], *ps: int) -> dict[str, float]:
    """计算百分位数。

    Args:
        data: 数值列表
        *ps: 百分位值（如 50, 90, 99）

    Returns:
        {"p50": v, "p90": v, ...}，data 为空时返回 0

    >>> percentiles([1,2,3,4,5], 50, 90)
    {'p50': 3.0, 'p90': 5.0}
    """
    if not data:
        return {f"p{p}": 0.0 for p in ps}
    s = sorted(data)
    n = len(s)
    return {f"p{p}": round(s[min(int(p / 100 * (n - 1)), n - 1)], 3) for p in ps}


def std(data: list[float]) -> float:
    """样本标准差。

    >>> round(std([2,4,4,4,5,5,7,9]), 2)
    2.14
    """
    if len(data) < 2:
        return 0.0
    mean = sum(data) / len(data)
    return round((sum((x - mean) ** 2 for x in data) / (len(data) - 1)) ** 0.5, 3)


def avg(data: list[float]) -> float:
    """算术平均。"""
    return round(sum(data) / len(data), 3) if data else 0.0


def compute_stream_metrics(requests: list) -> dict:
    """从一批 RequestResult 计算流式性能指标。

    Returns:
        {
            "ttft": {avg, p50, p75, p90, p99},
            "tpot_ms": {avg, p50, p99},
            "decode_tps": {avg, p50, p99},
            "itl_max_ms": {avg, p50, p90, p99},
            "total_prompt_tokens": int,
            "total_completion_tokens": int,
        }
    """
    ok = [r for r in requests if r.ok]
    if not ok:
        return _empty_stream_metrics()

    ttfts = [r.ttft for r in ok]
    decode_times = [r.latency - r.ttft for r in ok]
    completions = [r.completion_tokens for r in ok]
    prompts = [r.prompt_tokens for r in ok]

    # TPOT (ms)
    tpots = [
        round(dt / ct * 1000, 2) if ct > 0 else 0.0
        for dt, ct in zip(decode_times, completions)
    ]
    # Decode TPS
    decode_tps_vals = [
        round(ct / dt, 1) if dt > 0 else 0.0
        for ct, dt in zip(completions, decode_times)
    ]
    # ITL max per request (ms)
    itl_maxes = []
    for r in ok:
        times = r.token_times
        if len(times) >= 2:
            itl_maxes.append(round(max(times[i] - times[i - 1] for i in range(1, len(times))) * 1000, 1))
        else:
            itl_maxes.append(0.0)

    return {
        "ttft": {
            "avg": avg(ttfts),
            **percentiles(ttfts, 50, 75, 90, 99),
        },
        "tpot_ms": {
            "avg": avg(tpots),
            **percentiles(tpots, 50, 75, 90, 99),
        },
        "decode_tps": {
            "avg": avg(decode_tps_vals),
            **percentiles(decode_tps_vals, 50, 99),
        },
        "itl_max_ms": {
            "avg": avg(itl_maxes),
            **percentiles(itl_maxes, 50, 90, 99),
        },
        "total_prompt_tokens": sum(prompts),
        "total_completion_tokens": sum(completions),
    }


def _empty_stream_metrics() -> dict:
    zero = {"avg": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0, "p99": 0.0}
    return {
        "ttft": dict(zero),
        "tpot_ms": {"avg": 0.0, "p50": 0.0, "p99": 0.0},
        "decode_tps": {"avg": 0.0, "p50": 0.0, "p99": 0.0},
        "itl_max_ms": dict(zero),
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
    }
