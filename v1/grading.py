"""评分策略注册中心。

每个评分函数: grade(output_text, q) -> (is_correct, predicted_str)
  - output_text: 模型的原始回复文本
  - q: 统一格式的题目 dict（含 kind, answer, options 等）
  - 返回: (是否正确, 预测的答案字符串)
"""

from __future__ import annotations

import re
import typing

GRADING_REGISTRY: dict[str, typing.Callable] = {}


def register(key: str):
    """注册评分函数的装饰器。"""
    def decorator(fn):
        GRADING_REGISTRY[key] = fn
        return fn
    return decorator


def grade(output_text: str | None, q: dict) -> tuple[bool, str]:
    """统一评分入口。"""
    kind = q.get("kind", "mc")
    fn = GRADING_REGISTRY.get(kind)
    if fn is None:
        raise ValueError(f"未知评分策略 '{kind}'")
    return fn(output_text, q)


# ── MC（选择题）──────────────────────────────────────────────


@register("mc")
def grade_mc(output_text: str | None, q: dict) -> tuple[bool, str]:
    """选择题评分：优先匹配 'answer is X' 模式，否则取最后一个独立字母。"""
    if not output_text:
        return False, "?"
    options = q.get("options") or []
    max_letter = chr(ord("A") + len(options) - 1) if options else "J"
    text = output_text.strip()

    # 策略 1: 匹配 "the answer is X" / "correct answer is X" / "answer: X" 等模式
    patterns = [
        rf"(?:the\s+)?(?:correct\s+)?answer\s+(?:is\s+)?[:：]?\s*\b([A-{max_letter}])\b",
        rf"(?:therefore|thus|so|hence)\s+(?:the\s+)?(?:correct\s+)?answer\s+(?:is\s+)?[:：]?\s*\b([A-{max_letter}])\b",
        rf"选项\s*[:：]?\s*([A-{max_letter}])",
        rf"选\s*([A-{max_letter}])",
    ]
    for pat in patterns:
        m = re.findall(pat, text, re.IGNORECASE)
        if m:
            predicted = m[-1].upper()
            return predicted == q["answer"].upper(), predicted

    # 策略 2: 取最后一个独立字母
    pattern = rf"\b([A-{max_letter}])\b"
    m = re.findall(pattern, text, re.IGNORECASE)
    if not m:
        return False, "?"
    predicted = m[-1].upper()
    return predicted == q["answer"].upper(), predicted


# ── Numeric（整数答案）────────────────────────────────────────


@register("numeric")
def grade_numeric(output_text: str | None, q: dict) -> tuple[bool, str]:
    """整数答案评分：提取模型输出最后一个整数，提取 GT 整数，比较。"""
    if not output_text:
        return False, "?"

    # 模型输出：取最后一个整数
    nums = re.findall(r"\d+", output_text)
    if not nums:
        return False, "?"
    pred_int = int(nums[-1])

    # GT：取第一个整数（处理 "336°" → 336）
    gt_nums = re.findall(r"\d+", str(q["answer"]))
    if not gt_nums:
        return False, str(pred_int)
    gt_int = int(gt_nums[0])

    return pred_int == gt_int, str(pred_int)


# ── LaTeX（数学表达式）───────────────────────────────────────


@register("latex")
def grade_latex(output_text: str | None, q: dict) -> tuple[bool, str]:
    """LaTeX 答案评分：去 \boxed{}，归一化后比较。"""
    if not output_text:
        return False, "?"

    # 从模型输出提取 \boxed{} 中的内容，没有则取全文
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", output_text)
    predicted = boxed[-1] if boxed else output_text.strip()

    # 归一化
    def _normalize(s: str) -> str:
        s = s.strip()
        s = re.sub(r"\\left\s*", "", s)
        s = re.sub(r"\\right\s*", "", s)
        s = re.sub(r"\\dfrac", "\\frac", s)
        s = re.sub(r"\\tfrac", "\\frac", s)
        s = re.sub(r"\\,|\;|\\!|~", "", s)
        s = re.sub(r"\s+", "", s)
        s = s.strip("{}")
        return s

    pred_norm = _normalize(predicted)
    gt_norm = _normalize(str(q["answer"]))

    return pred_norm == gt_norm, predicted


# ── Text（短文本事实答案）────────────────────────────────────


@register("text")
def grade_text(output_text: str | None, q: dict) -> tuple[bool, str]:
    """文本答案评分：归一化后精确匹配或包含匹配。"""
    if not output_text:
        return False, "?"

    def _normalize(s: str) -> str:
        s = s.strip().lower()
        s = re.sub(r"[^\w\s]", "", s)  # 去标点
        s = re.sub(r"\s+", " ", s)       # 压缩空格
        return s.strip()

    pred_norm = _normalize(output_text)
    gt_norm = _normalize(str(q["answer"]))

    if pred_norm == gt_norm:
        return True, output_text.strip()

    # 短答案互相包含即算对
    if len(gt_norm) <= 30 and (gt_norm in pred_norm or pred_norm in gt_norm):
        return True, output_text.strip()

    return False, output_text.strip()
