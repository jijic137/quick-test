"""配置加载 — 统一管理所有参数，CLI > config.json > 内置默认值。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# ── 内置默认值（用户什么都不配也能跑） ──────────────────────
DEFAULTS = {
    "url": "",
    "key": "",
    "model": "",
    "concurrency": 500,
    "requests": 1000,
    "timeout": 600,
    "input_tokens": 10000,
    "max_output_tokens": 200,
    "context_targets": [128000, 256000, 512000, 1000000],
    "dataset_sample": 200,
    "datasets": ["mmlu_pro", "aime2025", "math500", "aa_omniscience"],
    "dataset_samples": {"aime2025": 0, "math500": 100, "aa_omniscience": 100},
}


@dataclass
class Config:
    """基准测试配置 — 单次解析后不可变。"""

    url: str
    key: str
    model: str
    concurrency: int = 500
    requests: int = 1000
    timeout: int = 600
    input_tokens: int = 10000
    max_output_tokens: int = 200
    context_targets: list[int] = field(default_factory=lambda: [128000, 256000, 512000, 1000000])
    dataset_sample: int = 500  # 全局采样题数，0=全量
    datasets: list[str] = field(default_factory=lambda: ["mmlu_pro"])
    dataset_samples: dict[str, int] = field(default_factory=dict)  # 每数据集采样覆盖
    output: str = ""  # 输出 HTML 路径，空=自动生成

    @classmethod
    def from_defaults(cls) -> Config:
        """纯内置默认值，用于 --help 等场景。"""
        return cls(**DEFAULTS)

    @classmethod
    def from_file(cls, path: str | Path) -> Config:
        """从 JSON 配置文件加载。"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"配置文件不存在: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        api = data.get("api", {})
        bench = data.get("benchmark", {})
        ctx = data.get("context", {})
        ds = data.get("dataset", {})

        return cls(
            url=api.get("url", DEFAULTS["url"]),
            key=api.get("key", DEFAULTS["key"]),
            model=api.get("model", DEFAULTS["model"]),
            concurrency=bench.get("concurrency", DEFAULTS["concurrency"]),
            requests=bench.get("requests", DEFAULTS["requests"]),
            timeout=api.get("timeout", DEFAULTS["timeout"]),
            input_tokens=_parse_tokens(bench.get("input_tokens", DEFAULTS["input_tokens"])),
            max_output_tokens=bench.get("max_output_tokens", DEFAULTS["max_output_tokens"]),
            context_targets=ctx.get("targets", DEFAULTS["context_targets"]),
            dataset_sample=ds.get("sample", DEFAULTS["dataset_sample"]),
            datasets=ds.get("datasets", DEFAULTS["datasets"]),
            dataset_samples=ds.get("samples", DEFAULTS["dataset_samples"]),
            output=data.get("output", ""),
        )

    def apply_cli(self, args) -> Config:
        """CLI 参数覆盖配置文件中的值。"""
        # dataset_sample: 0 是合法值（全量），不能用 or 判断
        ds = getattr(args, "dataset_sample", None)
        ds_val = self.dataset_sample if ds is None else ds

        # --datasets 逗号分隔
        datasets = self.datasets
        if hasattr(args, "datasets") and args.datasets:
            datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

        return Config(
            url=args.url or self.url,
            key=args.key or self.key,
            model=args.model or self.model,
            concurrency=args.concurrency or self.concurrency,
            requests=args.requests or self.requests,
            timeout=args.timeout or self.timeout,
            input_tokens=args.input_tokens or self.input_tokens,
            max_output_tokens=args.max_output_tokens or self.max_output_tokens,
            context_targets=self.context_targets,
            dataset_sample=ds_val,
            datasets=datasets,
            dataset_samples=self.dataset_samples,
            output=args.output or self.output,
        )

    def validate(self) -> list[str]:
        """校验必填字段，返回错误列表（空=通过）。"""
        errors = []
        if not self.url:
            errors.append("API URL 未配置（--url 或 config.json 中 api.url）")
        if not self.model:
            errors.append("模型名未配置（--model 或 config.json 中 api.model）")
        if self.concurrency < 1:
            errors.append(f"并发数必须 >= 1，当前值: {self.concurrency}")
        if self.requests < 1:
            errors.append(f"请求数必须 >= 1，当前值: {self.requests}")
        return errors


# ── 工具函数 ──────────────────────────────────────────────

def _parse_tokens(value) -> int:
    """解析 token 数，支持 int、str("1k"/"8k"/"1m")。"""
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    value = str(value).strip().lower()
    if value.endswith("k"):
        return int(float(value[:-1]) * 1000)
    if value.endswith("m"):
        return int(float(value[:-1]) * 1_000_000)
    return int(value)


def parse_token_count(value: str) -> int:
    """CLI 参数解析：支持 k/m 后缀。"""
    return _parse_tokens(value)
