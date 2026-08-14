"""HTML 报告生成器 — 将 BenchmarkResult 列表渲染为 Chart.js 深色仪表盘。"""

from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from benchmark import BenchmarkResult
from config import Config

HERE = Path(__file__).resolve().parent
TZ_BJ = timezone(timedelta(hours=8))


def render_report(
    results: list[BenchmarkResult],
    cfg: Config,
    output_path: Path,
    test_time: str,
    total_elapsed: float,
) -> None:
    """生成自包含的 HTML 仪表盘文件。

    Args:
        results: 所有测试结果
        cfg: 测试配置
        output_path: 输出 .html 路径
        test_time: 测试时间字符串
        total_elapsed: 总耗时 (s)
    """
    # ── 数据准备 ──
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    pass_rate = f"{passed / total * 100:.1f}%" if total else "N/A"

    # 构造报告数据
    report_data = {
        "meta": {
            "test_time": test_time,
            "generated_at": datetime.now(TZ_BJ).strftime("%Y-%m-%d %H:%M:%S"),
            "model": cfg.model,
            "url": cfg.url,
            "concurrency": cfg.concurrency,
            "requests": cfg.requests,
            "input_tokens": cfg.input_tokens,
            "total_elapsed": total_elapsed,
            "context_targets": cfg.context_targets,
        },
        "summary": {
            "total": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": pass_rate,
        },
        "tests": [_serialize_result(r) for r in results],
    }

    # ── Jinja2 渲染 ──
    env = Environment(
        loader=FileSystemLoader(str(HERE)),
        autoescape=select_autoescape(["html"]),
    )

    def _metric_short(t: dict) -> str:
        """为汇总表生成单行关键指标文本。"""
        name = t.get("name", "")
        if "TC-01" in name:
            return f'HTTP 200 · {t.get("avg_latency", "?")}s'
        if "TC-02" in name:
            return f'峰值 TPS {t.get("tps", "?")} · Decode {t.get("decode_tps", "?")} tok/s'
        if "TC-03" in name:
            ok = t.get("ok", 0)
            failed = sum(1 for r in t.get("requests", []) if not r.get("ok"))
            return f'{ok}/{ok + failed} 档通过'
        if "TC-04" in name:
            return f'{t.get("ok", 0)}/{t.get("total", 0)} 成功 · {t.get("elapsed", "?")}s'
        # 任意数据集评测（检测 _dataset_detail 或 _mmlu_detail）
        dd = t.get("_dataset_detail") or t.get("_mmlu_detail")
        if dd:
            return f'准确率 {dd.get("accuracy", "?")}% · {dd.get("correct", 0)}/{dd.get("total", 0)}'
        return "—"

    env.globals["_metric_short"] = _metric_short

    template = env.get_template("dashboard.html")
    html = template.render(
        report_json=json.dumps(report_data, ensure_ascii=False, default=str),
        **report_data,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    print(f"[OK] HTML 仪表盘已写入: {output_path}")


def _serialize_result(r: BenchmarkResult) -> dict:
    """将 BenchmarkResult 转为 JSON 友好的 dict。"""
    return {
        "name": r.name,
        "passed": r.passed,
        "concurrency": r.concurrency,
        "total": r.total,
        "ok": r.ok,
        "fail": r.fail,
        "elapsed": r.elapsed,
        "tps": r.tps,
        "decode_tps": r.decode_tps,
        "prefill_tps": r.prefill_tps,
        "avg_latency": r.avg_latency,
        "success_rate": r.success_rate,
        "ttft": r.ttft,
        "tpot_ms": r.tpot_ms,
        "decode_tps_stats": r.decode_tps_stats,
        "itl_max_ms": r.itl_max_ms,
        "error_dist": r.error_dist,
        "errors_sample": r.errors_sample,
        "_detail": getattr(r, "_detail", None),
        "_mmlu_detail": getattr(r, "_mmlu_detail", None),
        "_dataset_detail": getattr(r, "_dataset_detail", None),
        "_io_distribution": getattr(r, "_io_distribution", None),
        # 只传请求摘要，不传全部原始数据（避免 HTML 过大）
        "request_count": len(r.requests),
        "requests": [
            {
                "ok": req.ok,
                "latency": req.latency,
                "ttft": req.ttft,
                "prompt_tokens": req.prompt_tokens,
                "completion_tokens": req.completion_tokens,
                "total_tokens": req.total_tokens,
                "error_category": req.error_category,
                "error": req.error[:80] if req.error else "",
            }
            for req in r.requests[:200]  # 最多保留 200 条明细
        ],
    }
