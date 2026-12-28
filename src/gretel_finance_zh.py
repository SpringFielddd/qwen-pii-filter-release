"""Gretel 金融文档中文翻译的成对 PII 标记、结构保护与 span 重建。

大模型翻译标记之间的原值；本模块不生成或随机替换任何 PII。
不依赖 torch/vLLM，便于在本地对偏移和标记逻辑做单元测试。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from decimal import Decimal
from dataclasses import dataclass, field
from typing import Any

TOKEN_RE = re.compile(r"\[\[(/?)P(\d+)\]\]|\[\[K(\d+)\]\]")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
URL_RE = r"https?://[^\s<>\"']+"
XML_TAG_RE = r"</?[^>]+>"
JSON_KEY_RE = r'"[^"\n]+"(?=\s*:)'
STRUCTURED_CODE_RE = (
    r"\b(?:USD|GBP|EUR|CNY|JPY|CHF|CAD|AUD|CRED|DEBT|"
    r"fixed|semiannual|annual|annually|quarterly|monthly|weekly|daily)\b"
)
MACHINE_DOCUMENT_TYPES = {"mt940", "fix", "edi", "bai", "sql", "diff", "python"}
XML_DOCUMENT_TYPES = {"fpml", "xbrl", "xml", "html"}

# 这些类别的字符内容没有自然语言可译，必须保持原值。
PRESERVE_VALUE_LABELS = {
    "account_number", "api_key", "bank_routing_number", "bban", "credit_card_number",
    "credit_card_security_code", "customer_id", "driver_license_number", "email",
    "employee_id", "iban", "ipv4", "ipv6", "passport_number", "password",
    "phone_number", "ssn", "swift_bic_code", "user_name", "account_pin",
    "local_latlng", "crypto_wallet_number", "license_plate", "vehicle_identification_number",
}
TEMPORAL_LABELS = {"date", "date_of_birth", "date_time", "time"}
MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}
RELATIVE_TEMPORAL = {
    "today": {"今天", "今日"}, "tomorrow": {"明天"},
    "yesterday": {"昨天"}, "now": {"现在"},
}


class SpanError(ValueError):
    """输入标注或模型译文不满足可逆转换要求。"""


@dataclass
class ProtectedRecord:
    text: str
    mapping: list[dict[str, Any]]
    keep_mapping: list[str] = field(default_factory=list)
    duplicate_spans: int = 0
    value_mismatches: int = 0


def parse_spans(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = json.loads(raw) if raw.strip() else []
    if not isinstance(raw, list):
        raise SpanError(f"pii_spans 不是列表: {type(raw).__name__}")
    result = []
    for item in raw:
        if not isinstance(item, dict):
            raise SpanError("span 条目不是对象")
        result.append({
            "start": int(item["start"]),
            "end": int(item["end"]),
            "label": str(item["label"]),
            "value": str(item.get("value", "")),
        })
    return result


def _protect_chunk(chunk: str, document_type: str, keep_mapping: list[str]) -> str:
    """保护非 PII 的结构化内容；KEEP 的内容对模型隐藏。"""
    if not chunk:
        return chunk

    def stash(value: str) -> str:
        index = len(keep_mapping)
        keep_mapping.append(value)
        return f"[[K{index}]]"

    kind = document_type.strip().lower()
    if kind in MACHINE_DOCUMENT_TYPES or kind.startswith(("mt940", "fix", "edi", "bai")):
        return stash(chunk)

    patterns = [URL_RE]
    if kind in XML_DOCUMENT_TYPES or re.search(r"</?[A-Za-z_][^>]*>", chunk):
        patterns.extend([XML_TAG_RE, STRUCTURED_CODE_RE])
    elif kind == "json":
        patterns.append(JSON_KEY_RE)
    if not patterns:
        return chunk
    combined = re.compile("|".join(f"(?:{pattern})" for pattern in patterns))
    return combined.sub(lambda match: stash(match.group()), chunk)


def protect_pii_spans(text: str, raw_spans: Any, document_type: str = "") -> ProtectedRecord:
    """用成对标记包裹原始 PII，并保护非 PII 的结构化文本。"""
    if not isinstance(text, str):
        raise SpanError("正文不是字符串")
    spans = parse_spans(raw_spans)
    unique = {}
    duplicates = 0
    mismatches = 0
    for span in spans:
        start, end = span["start"], span["end"]
        if start < 0 or end <= start or end > len(text):
            raise SpanError(f"span 越界: {start}:{end} / text={len(text)}")
        actual = text[start:end]
        if span["value"] and span["value"] != actual:
            mismatches += 1
        span["value"] = actual
        key = (start, end, span["label"])
        if key in unique:
            duplicates += 1
            continue
        unique[key] = span

    ordered = sorted(unique.values(), key=lambda x: (x["start"], x["end"]))
    previous_end = -1
    for span in ordered:
        if span["start"] < previous_end:
            raise SpanError("存在重叠 span；需先制定重叠标注处理规则")
        previous_end = span["end"]

    pieces = []
    mapping = []
    keep_mapping = []
    cursor = 0
    for index, span in enumerate(ordered):
        pieces.append(_protect_chunk(text[cursor:span["start"]], document_type, keep_mapping))
        pieces.append(f"[[P{index}]]{span['value']}[[/P{index}]]")
        mapping.append({
            "index": index,
            "label": span["label"],
            "value": span["value"],
            "original_start": span["start"],
            "original_end": span["end"],
        })
        cursor = span["end"]
    pieces.append(_protect_chunk(text[cursor:], document_type, keep_mapping))
    return ProtectedRecord("".join(pieces), mapping, keep_mapping, duplicates, mismatches)


def restore_translated_pii(
    translated: str,
    mapping: list[dict[str, Any]],
    keep_mapping: list[str] | None = None,
    validate_temporal: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """解析成对 PII/KEEP 标记，重建最终文本和字符级 span。"""
    keep_mapping = keep_mapping or []
    by_index = {str(item["index"]): item for item in mapping}
    pieces = []
    spans = []
    sources = []
    seen_open = set()
    seen_close = set()
    seen_keep = set()
    keep_order = []
    active = None
    cursor = 0
    output_len = 0

    for match in TOKEN_RE.finditer(translated):
        prefix = translated[cursor:match.start()]
        pieces.append(prefix)
        output_len += len(prefix)
        closing, pii_index, keep_index = match.groups()
        if keep_index is not None:
            if active is not None:
                raise SpanError("KEEP 标记不能位于 PII 内部")
            if keep_index in seen_keep:
                raise SpanError(f"KEEP 标记重复: [[K{keep_index}]]")
            if int(keep_index) >= len(keep_mapping):
                raise SpanError(f"未知 KEEP 标记: [[K{keep_index}]]")
            seen_keep.add(keep_index)
            keep_order.append(keep_index)
            value = keep_mapping[int(keep_index)]
            pieces.append(value)
            output_len += len(value)
        elif closing:
            if pii_index not in by_index:
                raise SpanError(f"未知 PII 结束标记: [[/P{pii_index}]]")
            if active is None or active[0] != pii_index:
                raise SpanError(f"PII 结束标记配对错乱: [[/P{pii_index}]]")
            if pii_index in seen_close:
                raise SpanError(f"PII 结束标记重复: [[/P{pii_index}]]")
            seen_close.add(pii_index)
            start = active[1]
            if output_len <= start:
                raise SpanError(f"PII 译值为空: P{pii_index}")
            item = by_index[pii_index]
            spans.append({"label": item["label"], "start": start, "end": output_len, "value": ""})
            sources.append(item)
            active = None
        else:
            if pii_index not in by_index:
                raise SpanError(f"未知 PII 开始标记: [[P{pii_index}]]")
            if active is not None:
                raise SpanError("PII 标记不支持嵌套")
            if pii_index in seen_open:
                raise SpanError(f"PII 开始标记重复: [[P{pii_index}]]")
            seen_open.add(pii_index)
            active = (pii_index, output_len)
        cursor = match.end()

    if active is not None:
        raise SpanError(f"PII 缺少结束标记: P{active[0]}")
    pieces.append(translated[cursor:])
    text = "".join(pieces)

    missing_open = set(by_index) - seen_open
    missing_close = set(by_index) - seen_close
    if missing_open or missing_close:
        raise SpanError(f"PII 标记缺失: open={sorted(missing_open)}, close={sorted(missing_close)}")
    expected_keep = {str(i) for i in range(len(keep_mapping))}
    if seen_keep != expected_keep:
        raise SpanError(f"KEEP 标记缺失: {sorted(expected_keep - seen_keep)}")
    if keep_order != [str(i) for i in range(len(keep_mapping))]:
        raise SpanError("KEEP 标记顺序发生变化")
    if "[[P" in text or "[[/P" in text or "[[K" in text:
        raise SpanError("译文包含无法识别或残留的标记")
    if not text.strip():
        raise SpanError("译文为空")

    for span, source in zip(spans, sources):
        span["value"] = text[span["start"]:span["end"]]
        original = source["value"]
        if source["label"] in PRESERVE_VALUE_LABELS and span["value"] != original:
            raise SpanError(f"{source['label']} 必须保持原值: P{source['index']}")
        if validate_temporal and source["label"] in TEMPORAL_LABELS:
            _validate_temporal_value(source["label"], original, span["value"])

    # 同一文档内，同标签、同原值的重复实体应得到相同译文。
    translated_values = {}
    for span, source in zip(spans, sources):
        key = (source["label"], source["value"])
        previous = translated_values.setdefault(key, span["value"])
        if previous != span["value"]:
            raise SpanError(f"同一实体重复出现时译文不一致: {source['label']}")
    return text, spans


def _without_spans(text: str, spans: list[dict[str, Any]]) -> str:
    result = text
    for span in sorted(spans, key=lambda x: x["start"], reverse=True):
        result = result[:span["start"]] + result[span["end"]:]
    return result


def _number_key(value):
    cleaned = value.replace(",", "")
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        return str(Decimal(cleaned).normalize())
    # 版本号、IP 片段等可能含多个点，不是十进制数；按各数字段比较。
    return tuple(str(int(part)) for part in re.findall(r"\d+", value))


def _number_counter(text: str, normalize_months: bool = False):
    if normalize_months:
        for name, number in MONTHS.items():
            text = re.sub(rf"\b{name}\b", f" {number} ", text, flags=re.I)
    # 01 与 1、1,000.00 与 1000 是等价格式，不应误判为数字篡改。
    return Counter(_number_key(x) for x in NUMBER_RE.findall(text))


def _validate_temporal_value(label: str, original: str, translated: str) -> None:
    """检查可明确解析的日期/时间语义，防止成对标记包住错误内容。"""
    original_clean = original.strip()
    translated_clean = translated.strip()
    relative = RELATIVE_TEMPORAL.get(original_clean.lower())
    if relative is not None:
        if translated_clean not in relative:
            raise SpanError(f"相对日期/时间译值不等价: {original!r} -> {translated!r}")
        return

    is_time = label == "time" and bool(re.search(r"\d{1,2}\s*:\d{2}", original))
    is_absolute_date = bool(re.search(r"\d{4}", original) or re.search(r"\b\d{1,2}[/-]\d{1,2}\b", original))
    if not is_time and not is_absolute_date:
        return

    target_numbers = _number_counter(translated, normalize_months=True)
    candidates = [_number_counter(original), _number_counter(original, normalize_months=True)]
    meridiem = re.search(r"\b(am|pm)\b", original, flags=re.I)
    if meridiem and re.search(r"\d{1,2}\s*:\d{2}", original):
        period = meridiem.group(1).lower()

        def to_24_hour(match):
            hour = int(match.group())
            if period == "pm" and hour < 12:
                hour += 12
            elif period == "am" and hour == 12:
                hour = 0
            return str(hour)

        alternative = re.sub(r"\b\d{1,2}(?=\s*:)", to_24_hour, original, count=1)
        candidates.extend([_number_counter(alternative), _number_counter(alternative, normalize_months=True)])
    if target_numbers not in candidates:
        raise SpanError(f"日期/时间译值与原值不等价: {original!r} -> {translated!r}")


def validate_non_pii_numbers(
    source_text: str,
    mapping: list[dict[str, Any]],
    translated_text: str,
    translated_spans: list[dict[str, Any]],
) -> None:
    """PII 之外的数字必须保持一致，防止金额、期限和编号被改写。"""
    source_spans = [{"start": x["original_start"], "end": x["original_end"]} for x in mapping]
    source_plain = _without_spans(source_text, source_spans)
    translated_plain = _without_spans(translated_text, translated_spans)
    if _number_counter(source_plain) != _number_counter(translated_plain):
        raise SpanError("PII 之外的数字或金额发生变化")


def normalize_model_output(text: str) -> str:
    """去除模型在普通标识符中自发添加的 Markdown 下划线转义。"""
    return text.replace("\\_", "_")


def contains_chinese(text: str, minimum: int = 2) -> bool:
    return len(CJK_RE.findall(text)) >= minimum
