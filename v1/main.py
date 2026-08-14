#!/usr/bin/env python3
"""LLM API 性能基准测试工具 — 傻瓜式一键测试，输出 HTML 仪表盘。

用法:
  python main.py --url URL --key KEY --model MODEL
  python main.py --config config.json
  python main.py -c 100 -n 500 -i 8k

输出:
  v1/output/ 目录下生成一个自包含的 HTML 仪表盘文件。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import urlparse


# ── 依赖自检 ──────────────────────────────────────────────
_REQUIRED = {
    "requests": "requests",
    "tiktoken": "tiktoken",
    "jinja2": "jinja2",
    "pyarrow": "pyarrow",
}

_MISSING = []
for _mod, _pkg in _REQUIRED.items():
    try:
        __import__(_mod)
    except ImportError:
        _MISSING.append(_pkg)

if _MISSING:
    print(f"[依赖] 缺少: {', '.join(_MISSING)}，正在自动安装...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q"] + _MISSING,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print("[依赖] 安装完成，继续运行...\n")


from config import Config, parse_token_count
from test_suite import build_all_tests

TZ_BJ = timezone(timedelta(hours=8))
HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LLM API 性能基准测试 — 5 项核心指标一键测试",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py -u https://api.example.com/v1/chat/completions -k sk-xxx -m deepseek-v4-pro
  python main.py --config config.json
  python main.py -u $URL -k $KEY -m gpt-4o -c 100 -n 500

配置文件格式见 config.example.json。CLI 参数优先级高于配置文件。
        """,
    )

    p.add_argument("--config", type=str, default="config.json",
                   help="JSON 配置文件路径 (默认: config.json)")
    p.add_argument("-u", "--url", type=str, default="",
                   help="API 接口地址")
    p.add_argument("-k", "--key", type=str, default="",
                   help="API Key")
    p.add_argument("-m", "--model", type=str, default="",
                   help="模型名称")
    p.add_argument("-c", "--concurrency", type=int, default=0,
                   help="并发数 (默认: 500)")
    p.add_argument("-n", "--requests", type=int, default=0,
                   help="总请求数 (默认: 1000)")
    p.add_argument("-t", "--timeout", type=int, default=0,
                   help="请求超时秒数 (默认: 600)")
    p.add_argument("-i", "--input-tokens", type=parse_token_count, default=0,
                   help="输入 token 数，支持 k/m 后缀 (默认: 10k)")
    p.add_argument("--max-output-tokens", type=int, default=0,
                   help="最大输出 token 数 (默认: 200)")
    p.add_argument("-o", "--output", type=str, default="",
                   help="输出 HTML 路径 (默认: 自动生成到 v1/output/)")
    p.add_argument("--datasets", type=str, default="",
                   help="评测数据集，逗号分隔 (默认: mmlu_pro)。"
                        "可选: mmlu_pro, aime2025, math500, gpqa_diamond, aa_omniscience")
    p.add_argument("--dataset-sample", type=int, default=0,
                   help="每个数据集的采样题数 (默认: 500, 0=全量)")

    return p.parse_args()


def main() -> int:
    args = parse_args()

    # ── 加载配置 ──
    config_path = Path(args.config)
    if config_path.exists():
        try:
            cfg = Config.from_file(config_path)
        except Exception as e:
            print(f"[ERROR] 配置文件读取失败: {e}")
            return 1
    else:
        cfg = Config.from_defaults()

    # CLI 覆盖
    cfg = cfg.apply_cli(args)

    # ── 校验 ──
    errors = cfg.validate()
    if errors:
        print("[ERROR] 配置错误:")
        for e in errors:
            print(f"  - {e}")
        print("\n请通过命令行参数或配置文件提供必要信息。")
        print("配置文件示例见 config.example.json\n")
        return 1

    # ── 输出路径 ──
    ts = datetime.now(TZ_BJ).strftime("%Y%m%d_%H%M%S")
    model_slug = cfg.model.replace("/", "-").replace("\\", "-")
    host = urlparse(cfg.url).hostname or "unknown"
    name_prefix = f"{model_slug}-{host}-{ts}"

    output_dir = HERE / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.output:
        html_path = Path(cfg.output)
    else:
        html_path = output_dir / f"{name_prefix}.html"

    # ── 打印配置 ──
    print("=" * 60)
    print("  LLM API 性能基准测试")
    print("=" * 60)
    print(f"  URL:      {cfg.url}")
    print(f"  Model:    {cfg.model}")
    print(f"  并发:     {cfg.concurrency}")
    print(f"  请求数:   {cfg.requests}")
    print(f"  输入:     {cfg.input_tokens // 1000}k tokens")
    print(f"  输出上限: {cfg.max_output_tokens} tokens")
    print(f"  超时:     {cfg.timeout}s")
    print(f"  上下文:   {[f'{t//1000}k' for t in cfg.context_targets]}")
    print(f"  数据集:   {', '.join(cfg.datasets)}")
    print(f"  输出:     {html_path}")
    print()

    # ── 执行测试 ──
    all_tests = build_all_tests(cfg)
    results = []
    total_pass = 0
    total_fail = 0

    print("[RUN] 开始执行测试...\n")
    t_start = time.perf_counter()

    for i, (tid, func, name) in enumerate(all_tests, 1):
        print(f"  [{i}/{len(all_tests)}] {tid} {name} ... ", end="", flush=True)
        try:
            r = func(cfg)
            results.append(r)
            if r.passed:
                total_pass += 1
                print(f"[PASS] ({r.elapsed}s)")
            else:
                total_fail += 1
                err_hint = r.errors_sample[0][:80] if r.errors_sample else ""
                print(f"[FAIL] {err_hint}")
        except Exception as e:
            total_fail += 1
            print(f"[ERROR] {e}")
            traceback.print_exc()
            # 创建一个伪失败结果
            from benchmark import BenchmarkResult
            results.append(BenchmarkResult(
                name=f"{tid} {name}",
                passed=False,
                errors_sample=[str(e)],
            ))

    total_elapsed = round(time.perf_counter() - t_start, 1)

    # ── 汇总 ──
    print(f"\n{'=' * 60}")
    print(f"  总计: {len(results)} 项 | 通过: {total_pass} | 失败: {total_fail}")
    print(f"  总耗时: {total_elapsed}s")
    print(f"{'=' * 60}\n")

    # ── 生成 HTML 报告 ──
    from reporter import render_report
    test_time = datetime.now(TZ_BJ).strftime("%Y-%m-%d %H:%M:%S")
    render_report(
        results=results,
        cfg=cfg,
        output_path=html_path,
        test_time=test_time,
        total_elapsed=total_elapsed,
    )

    print(f"[DONE] 报告已生成: {html_path}")
    print(f"       用浏览器打开即可查看。\n")
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
