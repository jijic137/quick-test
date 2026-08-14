"""多数据集下载、缓存与加载注册中心。

支持的数据集:
  - mmlu_pro      MMLU-Pro (MC A-J, parquet, TIGER-Lab/MMLU-Pro)
  - aime2025      AIME 2025 (numeric, JSONL x2, opencompass/AIME2025)
  - math500       MATH-500 (LaTeX, JSONL, AI-ModelScope/MATH-500)
  - gpqa_diamond  GPQA Diamond (MC A-D, CSV, Idavidrein/gpqa, gated 需手动下载)
  - aa_omniscience AA-Omniscience (text, CSV, ArtificialAnalysis/AA-Omniscience-Public)

下载源优先级: 魔搭 ModelScope (国内高速) -> HuggingFace -> 手动下载指引
"""

from __future__ import annotations

import json
import os
import random
import re
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable

import requests

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "datasets"


# ── 通用下载工具 ──────────────────────────────────────────────


def _download(url: str, dest: Path, timeout: int = 120) -> None:
    """下载文件到目标路径（原子写入）。"""
    resp = requests.get(url, timeout=timeout, stream=True)
    resp.raise_for_status()
    tmp = Path(str(dest) + ".tmp")
    with open(tmp, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    os.replace(str(tmp), str(dest))


def _download_zip(url: str, dest: Path) -> None:
    """下载 zip 包，解压出 test parquet 文件。"""
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(BytesIO(resp.content)) as z:
        test_files = [n for n in z.namelist() if "test" in n.lower() and n.endswith(".parquet")]
        if not test_files:
            raise FileNotFoundError("zip 中未找到 test parquet 文件")
        tmp = Path(str(dest) + ".tmp")
        with z.open(test_files[0]) as src, open(tmp, "wb") as dst:
            dst.write(src.read())
        os.replace(str(tmp), str(dest))


def _ms_api_url(repo: str, path: str) -> str:
    """构建魔搭 ModelScope API 下载 URL。"""
    return f"https://modelscope.cn/api/v1/datasets/{repo}/repo?Revision=master&FilePath={path}"


def _hf_raw_url(repo: str, path: str) -> str:
    """构建 HuggingFace 文件直链。"""
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def ensure_cached(
    cache_path: Path,
    primary_url: str,
    mirror_url: str | None = None,
    mirror_is_zip: bool = False,
    force: bool = False,
) -> Path:
    """确保文件已缓存到本地。

    优先从 primary_url 下载，失败则尝试 mirror_url，
    最后抛出带手动下载指引的 RuntimeError。
    """
    if cache_path.exists() and not force:
        return cache_path

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 主源
    print(f"[数据集] 下载 {cache_path.name} ...")
    try:
        _download(primary_url, cache_path)
        print(f"[数据集] 已缓存: {cache_path}")
        return cache_path
    except Exception as e:
        print(f"         主源失败: {e}")

    # 镜像
    if mirror_url:
        print(f"[数据集] 尝试镜像 ...")
        try:
            if mirror_is_zip:
                _download_zip(mirror_url, cache_path)
            else:
                _download(mirror_url, cache_path)
            print(f"[数据集] 已缓存: {cache_path}")
            return cache_path
        except Exception as e:
            print(f"         镜像失败: {e}")

    raise RuntimeError(
        f"下载失败，请手动下载到 {cache_path}\n"
        f"主源: {primary_url}\n"
        f"镜像: {mirror_url or '无'}"
    )


# ── 各数据集加载器 ─────────────────────────────────────────────


def _load_mmlu_pro(sample_size: int, seed: int) -> list[dict]:
    """加载 MMLU-Pro 数据集。"""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError("加载 MMLU-Pro 需要 pyarrow 库: pip install pyarrow")

    cache = CACHE_DIR / "mmlu_pro_test.parquet"
    ensure_cached(
        cache,
        _ms_api_url("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet"),
        mirror_url=_hf_raw_url("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet"),
    )

    table = pq.read_table(str(cache))
    df = table.to_pandas()

    questions = []
    for _, row in df.iterrows():
        ans_idx = int(row.get("answer_index", -1))
        if ans_idx >= 0:
            answer_letter = chr(ord("A") + ans_idx)
        else:
            ans_raw = str(row["answer"])
            answer_letter = chr(ord("A") + int(ans_raw)) if ans_raw.isdigit() else ans_raw.strip().upper()

        questions.append({
            "id": str(int(row["question_id"])),
            "question": str(row["question"]),
            "options": [str(o) for o in row["options"]],
            "answer": answer_letter,
            "answer_index": ans_idx,
            "category": str(row.get("category", row.get("src", "unknown"))),
            "kind": "mc",
        })

    return _sample(questions, sample_size, seed)


def _load_aime2025(sample_size: int, seed: int) -> list[dict]:
    """加载 AIME 2025 数据集（两卷 I/II）。"""
    cache_dir = CACHE_DIR / "aime2025"
    cache_dir.mkdir(parents=True, exist_ok=True)

    parts = ["aime2025-I.jsonl", "aime2025-II.jsonl"]
    all_records = []
    for fname in parts:
        cache = cache_dir / fname
        ensure_cached(
            cache,
            _ms_api_url("opencompass/AIME2025", fname),
            mirror_url=_hf_raw_url("opencompass/AIME2025", fname),
        )
        with open(cache, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    all_records.append(json.loads(line))

    questions = []
    mid = len(all_records) // 2
    for i, rec in enumerate(all_records):
        part_label = "AIME-I" if i < mid else "AIME-II"
        questions.append({
            "id": str(i),
            "question": str(rec["question"]),
            "options": None,
            "answer": str(rec["answer"]),
            "answer_index": None,
            "category": part_label,
            "kind": "numeric",
        })

    return _sample(questions, sample_size, seed)


def _load_math500(sample_size: int, seed: int) -> list[dict]:
    """加载 MATH-500 数据集。"""
    cache = CACHE_DIR / "math500" / "test.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    ensure_cached(
        cache,
        _ms_api_url("AI-ModelScope/MATH-500", "test.jsonl"),
        mirror_url=_hf_raw_url("HuggingFaceH4/MATH-500", "test.jsonl"),
    )

    questions = []
    with open(cache, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            questions.append({
                "id": str(i),
                "question": str(rec["problem"]),
                "options": None,
                "answer": str(rec["answer"]),
                "answer_index": None,
                "category": str(rec.get("subject", "unknown")),
                "kind": "latex",
            })

    return _sample(questions, sample_size, seed)


def _load_gpqa_diamond(sample_size: int, seed: int) -> list[dict]:
    """加载 GPQA Diamond 数据集（gated，需手动下载或 HF_TOKEN）。"""
    cache = CACHE_DIR / "gpqa_diamond.csv"

    # 已缓存直接跳过下载
    if cache.exists():
        return _parse_gpqa_csv(cache, sample_size, seed)

    # 尝试下载（原始数据集 gated，reupload 无选项）
    url = _hf_raw_url("Idavidrein/gpqa", "gpqa_diamond.csv")
    try:
        ensure_cached(cache, url)
    except RuntimeError as e:
        raise RuntimeError(
            f"GPQA Diamond 是 gated 数据集，需要以下任一方式:\n"
            f"1. 设置环境变量 HF_TOKEN=<你的 HuggingFace token> 后重试\n"
            f"2. 手动下载 gpqa_diamond.csv 放到 {cache}\n"
            f"   (访问 https://huggingface.co/datasets/Idavidrein/gpqa 同意后下载)\n"
            f"原始错误: {e}"
        )

    return _parse_gpqa_csv(cache, sample_size, seed)


def _parse_gpqa_csv(path: Path, sample_size: int, seed: int) -> list[dict]:
    """解析 GPQA Diamond CSV 为统一格式。"""
    import csv
    questions = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            correct = row.get("Correct Answer", row.get("correct_answer", ""))
            incorrects = [
                row.get(f"Incorrect Answer {j}", row.get(f"incorrect_answer_{j}", ""))
                for j in range(1, 4)
            ]
            # 随机打乱选项顺序
            options_text = [correct] + [x for x in incorrects if x]
            rng = random.Random(seed + i)
            rng.shuffle(options_text)
            answer_idx = options_text.index(correct)

            questions.append({
                "id": str(i),
                "question": str(row.get("Question", row.get("question", ""))),
                "options": options_text,
                "answer": chr(ord("A") + answer_idx),
                "answer_index": answer_idx,
                "category": str(row.get("Domain", row.get("domain", "GPQA"))),
                "kind": "mc",
            })

    return _sample(questions, sample_size, seed)


def _load_aa_omniscience(sample_size: int, seed: int) -> list[dict]:
    """加载 AA-Omniscience 数据集。"""
    cache = CACHE_DIR / "aa_omniscience.csv"
    ensure_cached(
        cache,
        _hf_raw_url(
            "ArtificialAnalysis/AA-Omniscience-Public",
            "AA-Omniscience_dataset_public.csv",
        ),
    )

    import csv
    questions = []
    with open(cache, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            questions.append({
                "id": str(row.get("question_id", i)),
                "question": str(row["question"]),
                "options": None,
                "answer": str(row["answer"]).strip(),
                "answer_index": None,
                "category": str(row.get("domain", row.get("topic", "unknown"))),
                "kind": "text",
            })

    return _sample(questions, sample_size, seed)


def _sample(questions: list[dict], sample_size: int, seed: int) -> list[dict]:
    """随机采样。"""
    if sample_size > 0 and sample_size < len(questions):
        rng = random.Random(seed)
        questions = rng.sample(questions, sample_size)
    return questions


# ── 注册表 ────────────────────────────────────────────────────


@dataclass
class DatasetSpec:
    """数据集规格。"""
    key: str
    name: str
    loader: Callable[[int, int], list[dict]]
    kind: str  # "mc" | "numeric" | "latex" | "text"
    description: str
    license: str
    gated: bool = False


DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "mmlu_pro": DatasetSpec(
        key="mmlu_pro", name="MMLU-Pro", loader=_load_mmlu_pro, kind="mc",
        description="多学科选择题（10 选项 A-J），12,032 题",
        license="MIT",
    ),
    "aime2025": DatasetSpec(
        key="aime2025", name="AIME2025", loader=_load_aime2025, kind="numeric",
        description="美国数学邀请赛 2025（两卷），整数答案，30 题",
        license="MIT",
    ),
    "math500": DatasetSpec(
        key="math500", name="MATH-500", loader=_load_math500, kind="latex",
        description="数学推理题，LaTeX 答案，500 题",
        license="MIT",
    ),
    "gpqa_diamond": DatasetSpec(
        key="gpqa_diamond", name="GPQA Diamond", loader=_load_gpqa_diamond, kind="mc",
        description="研究生水平选择题（4 选项 A-D），198 题（需手动下载）",
        license="CC-BY-4.0", gated=True,
    ),
    "aa_omniscience": DatasetSpec(
        key="aa_omniscience", name="AA-Omniscience", loader=_load_aa_omniscience, kind="text",
        description="事实知识题，短文本答案，600 题",
        license="Apache-2.0",
    ),
}


def load_dataset(key: str, sample_size: int = 0, seed: int = 42) -> list[dict]:
    """统一加载入口。"""
    spec = DATASET_REGISTRY.get(key)
    if spec is None:
        raise ValueError(
            f"未知数据集 '{key}'，可用: {', '.join(DATASET_REGISTRY.keys())}"
        )
    return spec.loader(sample_size, seed)


def list_datasets() -> list[DatasetSpec]:
    """列出所有已注册数据集。"""
    return list(DATASET_REGISTRY.values())
