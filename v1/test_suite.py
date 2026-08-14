"""5 个核心性能测试 — 每个返回 BenchmarkResult。"""

from __future__ import annotations

import random
import time

from benchmark import BenchmarkResult, run_benchmark
from config import Config
from http_client import (
    RequestResult,
    auto_request,
    build_messages,
    count_tokens,
    generate_text,
    non_stream_request,
)
from datasets import DATASET_REGISTRY, load_dataset
from grading import grade
from metrics import compute_stream_metrics


# ═══════════════════════════════════════════════════════════
# TC-01: 接口连通性
# ═══════════════════════════════════════════════════════════

def test_connectivity(cfg: Config) -> BenchmarkResult:
    """单次简单请求，验证 API 可达且正常返回 usage。"""
    r = auto_request(
        url=cfg.url, key=cfg.key, model=cfg.model,
        messages=[{"role": "user", "content": "Say 'hello' in one word."}],
        max_tokens=20, timeout=cfg.timeout, stream=False,
    )

    return BenchmarkResult(
        name="TC-01 接口连通性",
        passed=r.ok and r.total_tokens > 0,
        concurrency=1, total=1,
        ok=1 if r.ok else 0, fail=0 if r.ok else 1,
        elapsed=r.latency,
        requests=[r],
        tps=round(r.total_tokens / r.latency, 1) if r.latency > 0 else 0,
        avg_latency=r.latency,
        success_rate=100.0 if r.ok else 0.0,
        errors_sample=[] if r.ok else [r.error],
    )


# ═══════════════════════════════════════════════════════════
# TC-02: 并发梯度压测
# ═══════════════════════════════════════════════════════════

def test_concurrency_gradient(cfg: Config) -> BenchmarkResult:
    """8 档并发梯度（12.5%→100%），测量吞吐 + 流式延迟分位数。

    每级并发均输出: TPS / Decode TPS / Prefill TPS / TTFT分位数 / TPOT分位数 / ITL。
    """
    # 8 档均匀分布: 12.5%, 25%, 37.5%, 50%, 62.5%, 75%, 87.5%, 100%
    pcts = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
    levels = sorted(set(max(1, int(cfg.concurrency * p)) for p in pcts))
    n_levels = len(levels)

    # 均分请求数，余数摊到前几档
    base = max(20, cfg.requests // n_levels)
    remainder = cfg.requests - base * n_levels
    reqs_per_level = [base + (1 if i < remainder else 0) for i in range(n_levels)]

    print(f"         并发梯度: {levels} ({n_levels} 档)")
    print(f"         每档请求: {reqs_per_level} (总计 {sum(reqs_per_level)})")

    all_results: list[RequestResult] = []
    total_ok = 0
    total_fail = 0
    level_summaries: list[dict] = []

    t0 = time.perf_counter()

    for i, lvl in enumerate(levels):
        n = reqs_per_level[i]
        messages = build_messages(cfg.input_tokens, seed=lvl)
        max_out = cfg.max_output_tokens

        def worker(idx: int) -> RequestResult:
            msgs = [dict(m) for m in messages]
            msgs[-1]["content"] += f"\n\n[req:{idx}]"
            return auto_request(
                cfg.url, cfg.key, cfg.model, msgs,
                max_tokens=max_out, timeout=cfg.timeout, stream=True,
            )

        lr = run_benchmark(
            name=f"TC-02 并发={lvl}",
            worker_fn=worker,
            concurrency=lvl,
            total=n,
        )
        all_results.extend(lr.requests)
        total_ok += lr.ok
        total_fail += lr.fail

        # 每级都收集完整的流式分位数
        level_summaries.append({
            "concurrency": lvl,
            "requests": n,
            "ok": lr.ok, "fail": lr.fail,
            "elapsed": lr.elapsed,
            "tps": lr.tps,
            "decode_tps": lr.decode_tps,
            "prefill_tps": lr.prefill_tps,
            "avg_latency": lr.avg_latency,
            "success_rate": lr.success_rate,
            # 流式分位数（run_benchmark 已计算好）
            "ttft_avg": lr.ttft.get("avg", 0),
            "ttft_p50": lr.ttft.get("p50", 0),
            "ttft_p75": lr.ttft.get("p75", 0),
            "ttft_p90": lr.ttft.get("p90", 0),
            "ttft_p99": lr.ttft.get("p99", 0),
            "tpot_avg_ms": lr.tpot_ms.get("avg", 0),
            "tpot_p50_ms": lr.tpot_ms.get("p50", 0),
            "tpot_p99_ms": lr.tpot_ms.get("p99", 0),
            "decode_tps_avg": lr.decode_tps_stats.get("avg", 0),
            "decode_tps_p50": lr.decode_tps_stats.get("p50", 0),
            "itl_avg_ms": lr.itl_max_ms.get("avg", 0),
            "itl_p99_ms": lr.itl_max_ms.get("p99", 0),
        })

        if lvl != levels[-1]:
            time.sleep(0.5)

    elapsed = round(time.perf_counter() - t0, 2)
    best = max(level_summaries, key=lambda s: s["tps"]) if level_summaries else {"tps": 0}
    passed = total_ok > 0

    detail = {
        "mode": "gradient",
        "levels": level_summaries,
        "best_concurrency": best.get("concurrency", 0),
        "best_tps": best.get("tps", 0),
    }

    # 整体流式分位数（跨所有请求）
    overall = compute_stream_metrics(all_results)

    result = BenchmarkResult(
        name="TC-02 并发梯度 + 流式性能",
        passed=passed,
        concurrency=cfg.concurrency,
        total=sum(l["requests"] for l in level_summaries),
        ok=total_ok, fail=total_fail,
        elapsed=elapsed,
        requests=all_results,
        tps=float(best.get("tps", 0)),
        decode_tps=float(best.get("decode_tps", 0)),
        avg_latency=round(sum(r.latency for r in all_results if r.ok) / max(total_ok, 1), 3),
        success_rate=round(total_ok / max(total_ok + total_fail, 1) * 100, 1),
        ttft=overall["ttft"],
        tpot_ms=overall["tpot_ms"],
        decode_tps_stats=overall["decode_tps"],
        itl_max_ms=overall["itl_max_ms"],
    )
    result.__dict__["_detail"] = detail
    return result


# ═══════════════════════════════════════════════════════════
# TC-03: 上下文窗口验证
# ═══════════════════════════════════════════════════════════

def test_context_window(cfg: Config) -> BenchmarkResult:
    """在指定上下文长度阈值上验证 API 是否能正常处理。"""
    targets = sorted(cfg.context_targets, reverse=True)
    all_results: list[RequestResult] = []
    tiers: list[dict] = []

    prompt_tpl = "请用英文回复以下文本的第一个词和最后一个词: {padding}"

    for target in targets:
        padding = generate_text(target, seed=target // 1000)
        # 不要超出目标太多
        actual_tokens = count_tokens(padding)
        messages = [{"role": "user", "content": prompt_tpl.format(padding=padding)}]

        t0 = time.perf_counter()
        r = non_stream_request(
            cfg.url, cfg.key, cfg.model, messages,
            max_tokens=50, timeout=cfg.timeout,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        all_results.append(r)

        tiers.append({
            "target": target,
            "actual_input_tokens": actual_tokens,
            "ok": r.ok,
            "latency": elapsed,
            "error": r.error[:120] if r.error else "",
            "status_code": r.status_code,
        })

        status = "✓" if r.ok else "✗"
        print(f"         {target // 1000}k tokens -> {status} ({elapsed}s)")

        # 成功即停止更小的档位
        if r.ok and len(targets) > 1:
            remaining = targets[targets.index(target) + 1:]
            if remaining:
                print(f"         -> 跳过更小档位: {[f'{t//1000}k' for t in remaining]}")
            break

    any_ok = any(t["ok"] for t in tiers)
    passed_count = sum(1 for t in tiers if t["ok"])

    return BenchmarkResult(
        name="TC-03 上下文窗口",
        passed=any_ok,
        concurrency=1, total=len(targets),
        ok=passed_count, fail=len(targets) - passed_count,
        elapsed=sum(t["latency"] for t in tiers),
        requests=all_results,
        tps=0,
        avg_latency=round(sum(t["latency"] for t in tiers) / max(len(tiers), 1), 3),
        success_rate=round(passed_count / len(tiers) * 100, 1),
        errors_sample=[t["error"] for t in tiers if not t["ok"]],
    )


# ═══════════════════════════════════════════════════════════
# TC-04: IO 混合分布性能
# ═══════════════════════════════════════════════════════════

# 默认分位数锚点（与旧项目 test_cases.json TC-10 一致）
# 输入: P50=50K, P90=160K, P99=380K, avg≈80K
# 输出: P50=0.2K, P90=1.3K, P99=7K, avg≈0.6K
_DEFAULT_IN_ANCHORS = [
    [0.0, 2000], [0.5, 50000], [0.9, 160000], [0.99, 380000], [1.0, 380000],
]
_DEFAULT_OUT_ANCHORS = [
    [0.0, 50], [0.5, 200], [0.9, 1300], [0.99, 7000], [1.0, 7000],
]


def _is_context_error(r: RequestResult) -> bool:
    """判断是否上下文超限导致的失败。"""
    if r.status_code in (400, 413):
        return True
    err_lower = (r.error or "").lower()
    keywords = ["context", "token", "length", "limit", "maximum", "exceed",
                "too long", "truncat", "support", "too many"]
    return any(kw in err_lower for kw in keywords)


def _gen_io_mix_requests(n: int, in_anchors: list, out_anchors: list) -> list[dict]:
    """按分位数锚点线性插值生成 n 条 (input_tokens, output_tokens) 请求。

    anchors: [(percentile_rank 0~1, tokens), ...] 升序

    例如 rank=0.5 → input=50K, output=200（中位数）
        rank=0.9 → input=160K, output=1300（P90）
    """

    def lerp(anchors, rank):
        if rank <= anchors[0][0]:
            return anchors[0][1]
        if rank >= anchors[-1][0]:
            return anchors[-1][1]
        for i in range(len(anchors) - 1):
            r0, v0 = anchors[i]
            r1, v1 = anchors[i + 1]
            if r0 <= rank <= r1:
                return int(round(v0 + (v1 - v0) * (rank - r0) / (r1 - r0)))
        return anchors[-1][1]

    reqs = []
    for i in range(1, n + 1):
        rank = (i - 0.5) / n  # 0.25%, 0.75%, ... 99.75%
        inp = max(1, lerp(in_anchors, rank))
        outp = max(1, lerp(out_anchors, rank))
        reqs.append({"seq": i, "input_tokens": inp, "output_tokens": outp})
    return reqs


def test_io_mix(cfg: Config) -> BenchmarkResult:
    """按真实流量分位数（P50/P90/P99）线性插值生成 N 条请求，
    每条请求的 (input, output) 长度落在分布的对应位置，
    测量 TTFT / Decode TPS / TPOT 随输入规模的变化。

    默认分布: in P50=50K / P90=160K / P99=380K, out P50=0.2K / P90=1.3K / P99=7K
    """
    total = 100  # 固定 100 条，串行执行
    in_anchors = getattr(cfg, "io_in_anchors", None) or _DEFAULT_IN_ANCHORS
    out_anchors = getattr(cfg, "io_out_anchors", None) or _DEFAULT_OUT_ANCHORS

    reqs = _gen_io_mix_requests(total, in_anchors, out_anchors)

    # ── 上下文过滤：跳过 输入+输出 > 上下文上限的请求 ──
    max_ctx = getattr(cfg, "io_max_context", None)
    skipped = 0
    if max_ctx:
        kept = []
        for req in reqs:
            if req["input_tokens"] + req["output_tokens"] <= max_ctx:
                kept.append(req)
            else:
                req["status"] = "skipped"
                skipped += 1
        reqs = kept

    in_vals = sorted(set(r["input_tokens"] for r in reqs))
    out_vals = sorted(set(r["output_tokens"] for r in reqs))
    print(f"         IO分布: {len(reqs)} 条请求（已跳过 {skipped} 条超上下文）")
    print(f"         输入范围: {in_vals[0]//1000}K ~ {in_vals[-1]//1000}K tokens")
    print(f"         输出范围: {out_vals[0]} ~ {out_vals[-1]} tokens")

    # ── 小并发并行 ──
    io_concurrency = 5
    print(f"         执行模式: 并发={io_concurrency}（低并发，测纯输入规模影响）")
    _seed_base = random.randint(0, 100000)

    def worker(idx: int) -> RequestResult:
        req = reqs[idx]
        messages = build_messages(req["input_tokens"], seed=_seed_base + req["seq"])
        msgs = [dict(m) for m in messages]
        msgs[-1]["content"] += f"\n\n[seq:{req['seq']}]"
        r = auto_request(
            cfg.url, cfg.key, cfg.model, msgs,
            max_tokens=min(req["output_tokens"], cfg.max_output_tokens),
            timeout=cfg.timeout, stream=True,
        )
        # 兜底：API 可能不返回 prompt_tokens，用已知输入长度填充
        if r.ok and r.prompt_tokens == 0:
            r.prompt_tokens = req["input_tokens"]
        # 无论成功失败，都记录请求时的输入大小，确保图表有数据
        r._requested_input = req["input_tokens"]
        return r

    result = run_benchmark(
        name="TC-04 IO混合分布",
        worker_fn=worker,
        concurrency=io_concurrency,
        total=len(reqs),
    )

    result.name = "TC-04 IO混合分布"
    ok_count = result.ok
    all_results = result.requests

    # 兜底修复：流式请求可能不返回 prompt_tokens，用 _requested_input 填充
    for r in all_results:
        if r.prompt_tokens == 0 and getattr(r, '_requested_input', 0) > 0:
            r.prompt_tokens = r._requested_input

    # ── 按输入规模分桶，计算各分位的 TTFT / TPOT ──
    ok_reqs = [r for r in result.requests if r.ok]
    if ok_reqs:
        # 按 prompt_tokens 排序后取 P50/P90/P99 分位
        ok_sorted = sorted(ok_reqs, key=lambda r: r.prompt_tokens)
        n_ok = len(ok_sorted)

        def _p_val(idx_frac):
            i = min(int(idx_frac * (n_ok - 1)), n_ok - 1)
            r = ok_sorted[i]
            decode_t = r.latency - r.ttft if r.latency > r.ttft else 0.001
            return {
                "input_tokens": r.prompt_tokens,
                "output_tokens": r.completion_tokens,
                "ttft": r.ttft,
                "decode_tps": round(r.completion_tokens / decode_t, 1) if decode_t > 0 else 0,
                "tpot_ms": round(decode_t / max(r.completion_tokens, 1) * 1000, 1),
                "latency": r.latency,
            }

        # 附上分位摘要，供 dashboard 展示
        result.__dict__["_io_distribution"] = {
            "total": total,
            "ok": ok_count,
            "fail": len(reqs) - ok_count,
            "in_anchors": in_anchors,
            "out_anchors": out_anchors,
            "in_range": [in_vals[0], in_vals[-1]],
            "out_range": [out_vals[0], out_vals[-1]],
            "at_p50": _p_val(0.50),
            "at_p75": _p_val(0.75),
            "at_p90": _p_val(0.90),
            "at_p99": _p_val(0.99),
        }

    return result


# ═══════════════════════════════════════════════════════════
# TC-05: 多数据集评测
# ═══════════════════════════════════════════════════════════

# 按 kind 的 prompt 模板
_PROMPT_TEMPLATES = {
    "mc": (
        "Answer the following multiple-choice question. "
        "Reply with ONLY the letter ({letters}) of the correct answer, nothing else.\n\n"
        "{question}\n\n{options}"
    ),
    "numeric": (
        "Solve the following problem. "
        "Reply with ONLY a single integer, nothing else.\n\n"
        "{question}"
    ),
    "latex": (
        "Solve the following math problem. Show your work, "
        "then put your final answer inside \\boxed{{}}.\n\n"
        "{question}"
    ),
    "text": (
        "Answer the following question concisely and factually. "
        "Reply with ONLY the answer, nothing else.\n\n"
        "{question}"
    ),
}


def _build_prompt(q: dict) -> str:
    """根据题目 kind 构建 prompt。"""
    kind = q.get("kind", "mc")
    template = _PROMPT_TEMPLATES.get(kind, _PROMPT_TEMPLATES["mc"])

    if kind == "mc" and q.get("options"):
        opts = "\n".join(
            f"{chr(ord('A') + j)}. {opt}"
            for j, opt in enumerate(q["options"])
        )
        letters = f"A-{chr(ord('A') + len(q['options']) - 1)}"
        return template.format(question=q["question"], options=opts, letters=letters)
    else:
        return template.format(question=q["question"])


def test_dataset_eval(cfg: Config, key: str) -> BenchmarkResult:
    """通用数据集评测 — 根据 key 选择数据集和评分策略。"""
    spec = DATASET_REGISTRY.get(key)
    if spec is None:
        raise ValueError(f"未知数据集 '{key}'")

    # 采样数：优先用每数据集覆盖，其次用全局 dataset_sample
    n = cfg.dataset_samples.get(key, cfg.dataset_sample)
    print(f"         加载 {spec.name} 数据集（采样 {n} 题）...")

    try:
        questions = load_dataset(key, sample_size=n)
    except (ImportError, RuntimeError, ValueError) as e:
        print(f"         [SKIP] {e}")
        return BenchmarkResult(
            name=f"{spec.name}评测",
            passed=False, concurrency=1, total=0,
            errors_sample=[str(e)],
        )

    if not questions:
        print(f"         [SKIP] 数据集为空")
        return BenchmarkResult(
            name=f"{spec.name}评测",
            passed=False, concurrency=1, total=0,
            errors_sample=["数据集为空"],
        )

    correct = 0
    by_category: dict[str, dict] = {}
    wrong_samples: list[dict] = []
    all_results: list[RequestResult] = []
    t0 = time.perf_counter()

    for i, q in enumerate(questions):
        prompt = _build_prompt(q)

        r = non_stream_request(
            cfg.url, cfg.key, cfg.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            timeout=cfg.timeout,
        )
        all_results.append(r)

        cat = q.get("category", "default")
        if cat not in by_category:
            by_category[cat] = {"correct": 0, "total": 0}
        by_category[cat]["total"] += 1

        if r.ok:
            is_correct, predicted = grade(r.response_text, q)

            # 诊断：前 3 题
            if i < 3:
                raw = (r.response_text or "")[:200]
                print(f"\n         [DEBUG #{i+1}] expected={q['answer']} | "
                      f"predicted={predicted} | ok={r.ok} "
                      f"status={r.status_code}")
                print(f"         [DEBUG #{i+1}] raw_content='{raw}'")

            if is_correct:
                correct += 1
                by_category[cat]["correct"] += 1
            else:
                if len(wrong_samples) < 10:
                    wrong_samples.append({
                        "id": q["id"],
                        "category": cat,
                        "question": q["question"][:120],
                        "expected": q["answer"],
                        "got": predicted or "?",
                    })
        else:
            if len(wrong_samples) < 10:
                wrong_samples.append({
                    "id": q["id"],
                    "category": cat,
                    "question": q["question"][:120],
                    "expected": q["answer"],
                    "got": f"ERROR: {r.error[:60]}",
                })

        # 进度打印
        if (i + 1) % 50 == 0 or i == len(questions) - 1:
            acc = correct / (i + 1) * 100
            print(f"         [{i + 1}/{len(questions)}] 准确率: {acc:.1f}%")

    elapsed = round(time.perf_counter() - t0, 2)
    accuracy = round(correct / len(questions) * 100, 1)
    passed = accuracy > 0

    print(f"         完成: {correct}/{len(questions)} ({accuracy}%), 耗时 {elapsed}s")

    result = BenchmarkResult(
        name=f"{spec.name}评测",
        passed=passed,
        concurrency=1,
        total=len(questions),
        ok=correct, fail=len(questions) - correct,
        elapsed=elapsed,
        requests=all_results,
        tps=round(len(questions) / elapsed, 1) if elapsed > 0 else 0,
        avg_latency=round(sum(r.latency for r in all_results) / max(len(all_results), 1), 3),
        success_rate=accuracy,
    )

    # 附加评测详情
    result.__dict__["_dataset_detail"] = {
        "key": key,
        "name": spec.name,
        "kind": spec.kind,
        "total": len(questions),
        "correct": correct,
        "accuracy": accuracy,
        "by_category": {
            cat: {
                "correct": d["correct"],
                "total": d["total"],
                "accuracy": round(d["correct"] / d["total"] * 100, 1),
            }
            for cat, d in sorted(
                by_category.items(),
                key=lambda x: -x[1]["correct"] / max(x[1]["total"], 1),
            )
        },
        "wrong_samples": wrong_samples,
    }
    return result


# ── 静态测试（TC-01 ~ TC-04）────────────────────────────────

_STATIC_TESTS = [
    ("TC-01", test_connectivity, "接口连通性"),
    ("TC-02", test_concurrency_gradient, "并发梯度 + 流式性能"),
    ("TC-03", test_context_window, "上下文窗口"),
    ("TC-04", test_io_mix, "IO混合分布"),
]


def build_all_tests(cfg: Config) -> list:
    """构建完整测试列表 = 静态 + 动态数据集评测。"""
    from functools import partial

    tests = list(_STATIC_TESTS)
    for key in cfg.datasets:
        spec = DATASET_REGISTRY.get(key)
        if spec is None:
            print(f"[WARN] 未知数据集 '{key}'，已跳过")
            continue
        tests.append((
            spec.key.upper(),
            partial(test_dataset_eval, key=key),
            f"{spec.name}评测",
        ))
    return tests


# 兼容旧代码直接导入 ALL_TESTS（默认只有 MMLU-Pro）
from functools import partial

ALL_TESTS = _STATIC_TESTS + [
    ("TC-05", partial(test_dataset_eval, key="mmlu_pro"), "MMLU-Pro评测"),
]
