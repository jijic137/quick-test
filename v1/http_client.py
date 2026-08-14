"""HTTP 请求层 — 统一的流式/非流式 Chat Completions 请求。"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field

import requests

# ── tiktoken 可选 ──────────────────────────────────────────
try:
    import tiktoken

    _TIKENC = tiktoken.get_encoding("cl100k_base")
except ImportError:
    _TIKENC = None


# ── 数据模型 ──────────────────────────────────────────────

@dataclass
class RequestResult:
    """单次请求的完整结果。"""

    ok: bool = False
    status_code: int | None = None
    latency: float = 0.0  # 总耗时 (s)
    ttft: float = 0.0  # 首 token 到达时间 (s)，非流式=0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    token_times: list[float] = field(default_factory=list)  # 流式：每个 token 的相对时间戳
    response_text: str = ""  # 模型回复文本（非流式模式填充）
    error: str = ""
    error_category: str = ""


# ── Token 生成 ────────────────────────────────────────────

_BENCH_BASE = (
    "You are a senior software engineer with expertise in system design, "
    "distributed systems, databases, networking, security, and machine learning. "
    "You provide clear, well-structured technical explanations with practical examples.\n\n"
    "## System Design\nScalability: horizontal vs vertical scaling. Stateless services "
    "are easier to scale horizontally. Availability: measured in nines (99.9% = 8.76h "
    "downtime/year). Consistency: strong vs eventual. CAP theorem: choose two.\n\n"
    "## Databases\nSQL: ACID transactions, rich querying. NoSQL: flexible schemas, "
    "horizontal scaling. Indexing: B-tree for range, hash for equality.\n\n"
    "## API Design\nREST: resources as URLs. Rate limiting: token bucket, sliding window. "
    "Auth: JWT, OAuth 2.0, API keys.\n\n"
    "## Networking\nTCP: reliable delivery. UDP: low latency. HTTP/2: multiplexing. "
    "HTTP/3: QUIC. DNS: hierarchical naming.\n\n"
    "## Security\nDefense in depth. Least privilege. Zero trust. SQL injection: "
    "parameterized queries. XSS: output encoding.\n\n"
    "## Observability\nLogging, metrics, tracing. RED: Rate, Errors, Duration. "
    "Four Golden Signals: latency, traffic, errors, saturation.\n\n"
    "## CI/CD\nContinuous Integration. Continuous Delivery. Blue-green, canary, "
    "rolling deployments. Feature flags.\n\n"
)

_WORDS = [
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "it",
    "for", "not", "on", "with", "he", "as", "you", "do", "at", "this",
    "but", "his", "by", "from", "they", "we", "say", "her", "she", "or",
    "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "system", "data", "service", "request", "response", "server", "client",
    "process", "function", "method", "class", "object", "value", "result",
    "time", "state", "model", "network", "protocol", "memory", "storage",
]


def count_tokens(text: str) -> int:
    """精确 token 计数（tiktoken）或估算回退。"""
    if _TIKENC is not None:
        return len(_TIKENC.encode(text))
    return len(text) // 4


def generate_text(target_tokens: int, seed: int = 42) -> str:
    """生成恰好 ~target_tokens 的随机英文文本（避免重复导致模型空输出）。"""
    rng = random.Random(seed)
    if _TIKENC is None:
        words = []
        while len(" ".join(words)) < target_tokens * 4:
            words.append(rng.choice(_WORDS))
        return " ".join(words)[:target_tokens * 4]

    batch = max(50, target_tokens // 10)
    words = []
    while True:
        words.extend(rng.choices(_WORDS, k=batch))
        text = " ".join(words)
        tokens = _TIKENC.encode(text)
        if len(tokens) >= target_tokens:
            return _TIKENC.decode(tokens[:target_tokens])


def build_messages(input_tokens: int, user_question: str = None, seed: int = 42) -> list[dict]:
    """构建指定输入长度的 messages（system prompt 填充 + user message）。

    Args:
        input_tokens: 目标输入总 token 数
        user_question: 用户问题文本，默认使用通用问题
        seed: 随机种子
    """
    if user_question is None:
        user_question = (
            "Based on the technical reference above, write a comprehensive summary "
            "covering the most important concepts across all sections. Include specific "
            "technical details and best practices."
        )
    user_tok = count_tokens(user_question)
    system_tok = max(500, input_tokens - user_tok)
    system_text = generate_text(system_tok, seed=seed)

    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_question},
    ]


# ── 请求函数 ──────────────────────────────────────────────

def _build_headers(key: str) -> dict:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _categorize_error(error_msg: str, status_code: int | None) -> str:
    """错误归类。"""
    if not error_msg:
        return "未知"
    if "超时" in error_msg or "timeout" in error_msg.lower():
        return "超时"
    if "连接" in error_msg or "connection" in error_msg.lower():
        return "连接失败"
    if status_code == 429:
        return "限流(429)"
    if status_code and status_code >= 500:
        return f"服务端错误({status_code})"
    if status_code and status_code >= 400:
        return f"客户端错误({status_code})"
    return error_msg[:40]


def non_stream_request(
    url: str,
    key: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 100,
    timeout: int = 120,
) -> RequestResult:
    """非流式 Chat Completions 请求。"""
    result = RequestResult()
    t0 = time.perf_counter()

    try:
        resp = requests.post(
            url,
            headers=_build_headers(key),
            json={
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "stream": False,
            },
            timeout=(1200, timeout),
        )
        result.latency = round(time.perf_counter() - t0, 3)
        result.status_code = resp.status_code

        if resp.status_code == 200:
            body = resp.json()
            usage = body.get("usage", {})
            result.ok = True
            result.prompt_tokens = int(usage.get("prompt_tokens", 0))
            result.completion_tokens = int(usage.get("completion_tokens", 0))
            result.total_tokens = int(usage.get("total_tokens", 0))
            # 提取模型回复文本 (思考模型 content 为 null，需回退到 reasoning)
            try:
                msg = body["choices"][0]["message"]
                result.response_text = msg.get("content") or msg.get("reasoning") or msg.get("reasoning_content") or ""
            except Exception:
                pass
        else:
            try:
                err = resp.json().get("error", {})
                result.error = err.get("message", "") if isinstance(err, dict) else str(err)
            except Exception:
                result.error = resp.text[:300]
    except requests.exceptions.Timeout:
        result.latency = round(time.perf_counter() - t0, 3)
        result.error = "请求超时"
    except requests.exceptions.ConnectionError as e:
        result.latency = round(time.perf_counter() - t0, 3)
        result.error = f"连接失败: {e}"
    except Exception as e:
        result.latency = round(time.perf_counter() - t0, 3)
        result.error = str(e)

    result.error_category = _categorize_error(result.error, result.status_code)
    return result


def stream_request(
    url: str,
    key: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 300,
    timeout: int = 120,
) -> RequestResult:
    """流式 SSE Chat Completions 请求 — 采集逐 token 时间戳。"""
    result = RequestResult()
    t_start = time.perf_counter()

    try:
        resp = requests.post(
            url,
            headers=_build_headers(key),
            json={
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            stream=True,
            timeout=(1200, timeout),
        )
        result.status_code = resp.status_code

        if resp.status_code != 200:
            result.error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            result.latency = round(time.perf_counter() - t_start, 3)
            result.error_category = _categorize_error(result.error, result.status_code)
            return result

        first_token_ts = None
        first_chunk_ts = None
        completion_count = 0

        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break

            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            now = time.perf_counter()
            choices = chunk.get("choices", [])
            delta = choices[0].get("delta", {}) if choices else {}

            # 记录首个有效 chunk 时间
            if first_chunk_ts is None and delta:
                first_chunk_ts = now

            # 检查 content / reasoning (思考模型)
            content = delta.get("content")
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            has_content = (
                (content is not None and content != "")
                or (reasoning is not None and reasoning != "")
            )

            if has_content:
                if first_token_ts is None:
                    first_token_ts = now
                completion_count += 1
                result.token_times.append(round(now - t_start, 4))

            elif first_token_ts is None and any(
                v for k, v in delta.items() if k != "role" and v
            ):
                first_token_ts = now

            # usage 通常在最后一块
            if "usage" in chunk and chunk["usage"]:
                u = chunk["usage"]
                result.prompt_tokens = int(u.get("prompt_tokens", 0))
                result.completion_tokens = int(u.get("completion_tokens", 0))
                result.total_tokens = int(u.get("total_tokens", 0))
                ptd = u.get("prompt_tokens_details") or u.get("prompt_tokens_detail") or {}
                result.cached_tokens = int(ptd.get("cached_tokens", 0))

        result.latency = round(time.perf_counter() - t_start, 3)

        # ── TTFT 推算 ──
        if first_token_ts is not None:
            result.ttft = round(first_token_ts - t_start, 3)
        elif first_chunk_ts is not None:
            result.ttft = round(first_chunk_ts - t_start, 3)
        else:
            result.ttft = 0.001  # 兜底

        # usage 兜底
        if result.completion_tokens == 0 and completion_count > 0:
            result.completion_tokens = completion_count

        result.ok = first_token_ts is not None or (
            result.status_code == 200 and result.completion_tokens > 0
        )

        if not result.ok and not result.error:
            result.error = "未收到任何 token"

    except requests.exceptions.Timeout:
        result.latency = round(time.perf_counter() - t_start, 3)
        result.error = "请求超时"
    except requests.exceptions.ConnectionError as e:
        result.latency = round(time.perf_counter() - t_start, 3)
        result.error = f"连接失败: {e}"
    except Exception as e:
        result.latency = round(time.perf_counter() - t_start, 3)
        result.error = str(e)

    result.error_category = _categorize_error(result.error, result.status_code)
    return result


def auto_request(
    url: str,
    key: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 300,
    timeout: int = 120,
    stream: bool = True,
) -> RequestResult:
    """自动选择流式或非流式请求。"""
    if stream:
        return stream_request(url, key, model, messages, max_tokens, timeout)
    return non_stream_request(url, key, model, messages, max_tokens, timeout)
