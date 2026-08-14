"""MMLU-Pro 数据集加载（向后兼容垫片）。

新代码请使用 datasets.py 中的 load_dataset() 和 DATASET_REGISTRY。
本模块保留以确保现有导入不中断。
"""

from datasets import load_dataset as _load_mmlu_pro


def load_dataset(sample_size: int = 0, seed: int = 42) -> list[dict]:
    """加载 MMLU-Pro 数据集（代理到 datasets 模块）。"""
    return _load_mmlu_pro("mmlu_pro", sample_size, seed)


def get_answer_letter(options: list[str], answer_index: int) -> str:
    """将数字索引转为选项字母。"""
    return chr(ord("A") + answer_index) if 0 <= answer_index < 26 else "?"
