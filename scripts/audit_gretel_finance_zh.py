#!/usr/bin/env python3
"""对 clean 金融中文样本做独立语义与结构审计，原文件保持不变。"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

TEMPORAL_LABELS = {"date", "date_of_birth", "date_time", "time"}
FIELD_LABELS = {
    "date_of_birth": {"date of birth", "dob"},
    "street_address": {"address", "residential address", "street address", "mailing address"},
    "name": {"name", "full name", "full legal name", "first name", "last name"},
    "email": {"email", "email address"},
    "phone_number": {"phone", "phone number", "contact number", "telephone"},
}
FREQUENCY_TRANSLATIONS = {
    "today": {"今天", "今日"},
    "daily": {"每天", "每日", "每天一次", "一日一次"},
    "monthly": {"每月", "月度", "月", "按月", "每月一次"},
    "annually": {"每年", "年度", "每年一次", "一年一次", "按年"},
    "annual": {"每年", "年度", "全年", "每年一次", "一年一次", "按年"},
    "years": {"年", "年数", "年限", "年份"},
    "months": {"月", "个月", "月数"},
}
TEMPORAL_NOISE_EXACT = {"daily", "monthly", "annually", "annual", "month", "year", "months", "years"}
DURATION_RE = re.compile(
    r"\b(?:\d+\s*)?(?:business\s+)?(?:day|days|week|weeks|month|months|year|years|hour|hours)\b",
    re.I,
)
MACHINE_ENUMS = {
    "Bankruptcy", "Depreciation", "Counterparty", "FailureToPay", "InterestRateSwap",
    "ExecutionReport", "CrossOrder", "LegalName", "ConfirmingParty", "TradeParty",
    "Fixed", "Floating", "FixedRate", "FloatingRate",
}
MACHINE_CODES = {"USD", "GBP", "EUR", "CNY", "JPY", "CHF", "CAD", "AUD", "CRED", "DEBT"}
CHINESE_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
                  "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
BIG_UNITS = {"万": 10_000, "亿": 100_000_000}
AMOUNT_RE = re.compile(r"([零一二两三四五六七八九十百千万亿]+)(?:美元|英镑|欧元|元)")
ARABIC_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def reason(code, severity, detail):
    return {"code": code, "severity": severity, "detail": detail}


def translated_value(trace, item):
    raw = trace.get("normalized_translation") or trace["raw_translation"]
    index = item["index"]
    match = re.search(rf"\[\[P{index}\]\](.*?)\[\[/P{index}\]\]", raw, re.S)
    return match.group(1).strip() if match else None


def parse_chinese_integer(text):
    total = 0
    section = 0
    number = 0
    for char in text:
        if char in CHINESE_DIGITS:
            number = CHINESE_DIGITS[char]
        elif char in SMALL_UNITS:
            if number == 0:
                number = 1
            section += number * SMALL_UNITS[char]
            number = 0
        elif char in BIG_UNITS:
            if number:
                section += number
            if section == 0:
                section = 1
            total += section * BIG_UNITS[char]
            section = 0
            number = 0
        else:
            raise ValueError(f"无法解析中文数字: {text}")
    return total + section + number


def check_chinese_amounts(text):
    reasons = []
    for line in text.splitlines():
        # “单位：千美元”“以千美元计”是尺度声明，不是一笔 1000 美元的金额。
        if re.search(r"单位\s*[:：]|以.{0,8}(?:美元|英镑|欧元|元)计", line):
            continue
        arabic = {Decimal(x.replace(",", "")) for x in ARABIC_RE.findall(line)}
        if not arabic:
            continue
        for match in AMOUNT_RE.finditer(line):
            phrase = match.group(1)
            try:
                value = Decimal(parse_chinese_integer(phrase))
            except ValueError:
                continue
            if value not in arabic:
                reasons.append(reason(
                    "PIPELINE_CHINESE_AMOUNT_MISMATCH", "reject",
                    f"中文金额 {phrase}={value}，同行数字为 {sorted(map(str, arabic))}",
                ))
    return reasons


def _in_source_spans(start, end, spans):
    return any(start < span["original_end"] and end > span["original_start"] for span in spans)


def check_xml_enums(record, trace):
    doc_type = record.get("document_type")
    if doc_type not in {"FpML", "XBRL", "XML", "HTML"}:
        return []
    source = trace["source_text"]
    target = record["text"]
    source_nodes = list(re.finditer(r">([^<>]*)<", source))
    target_nodes = list(re.finditer(r">([^<>]*)<", target))
    if len(source_nodes) != len(target_nodes):
        return [reason("XML_TEXT_NODE_COUNT_CHANGED", "review",
                       f"文本节点数 {len(source_nodes)} -> {len(target_nodes)}")]
    reasons = []
    for source_node, target_node in zip(source_nodes, target_nodes):
        value = source_node.group(1).strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", value):
            continue
        is_machine = (bool(re.search(r"[a-z][A-Z]", value)) or value in MACHINE_ENUMS
                      or value in MACHINE_CODES or (value.isupper() and any(c.isdigit() for c in value)))
        if not is_machine:
            continue
        if _in_source_spans(source_node.start(1), source_node.end(1), trace["mapping"]):
            continue
        translated = target_node.group(1).strip()
        if translated != value:
            reasons.append(reason("PIPELINE_XML_ENUM_CHANGED", "reject",
                                  f"{value!r} -> {translated!r}"))
    return reasons


def _numeric_date_parts(value):
    match = re.fullmatch(r"(\d{1,2})([/-])(\d{1,2})\2(\d{4})", value)
    if not match:
        return None
    first, second = int(match.group(1)), int(match.group(3))
    if first > 12 and second > 12:
        return None
    return first, second, int(match.group(4)), match.group(2)


def _date_mapping(original, translated):
    source = _numeric_date_parts(original)
    target = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", translated or "")
    if not source or not target:
        return None
    first, second, year, separator = source
    target_year, month, day = map(int, target.groups())
    if year != target_year:
        return None
    if month == first and day == second:
        return separator, "same"
    if month == second and day == first:
        return separator, "swap"
    return None


def check_mixed_date_order(trace):
    mappings = set()
    for item in trace["mapping"]:
        if item["label"] not in TEMPORAL_LABELS:
            continue
        mapped = _date_mapping(item["value"], translated_value(trace, item))
        if mapped:
            mappings.add(mapped)
    by_separator = {}
    for separator, direction in mappings:
        by_separator.setdefault(separator, set()).add(direction)
    if any(len(directions) > 1 for directions in by_separator.values()):
        return [reason("AMBIGUOUS_MIXED_DATE_ORDER", "review",
                       "同格式数字日期出现不同的月日解释")]
    return []


def audit_record(record, trace):
    reasons = []
    doc_type = record.get("document_type")
    source_text = trace["source_text"]
    for item in trace["mapping"]:
        label = item["label"]
        original = item["value"].strip()
        lowered = original.lower()
        translated = translated_value(trace, item)

        if label in FIELD_LABELS and lowered in FIELD_LABELS[label]:
            reasons.append(reason("SOURCE_FIELD_LABEL", "reject", f"{label}: {original!r}"))
        if doc_type == "CSV" and (chr(34) + "," + chr(34) in original or "\n" in original):
            reasons.append(reason("SOURCE_CROSS_COLUMN_SPAN", "reject", repr(original)))
        if label in {"name", "first_name", "last_name"} and re.fullmatch(r"\d{6,}", original):
            reasons.append(reason("SOURCE_NAME_NOT_PERSON", "reject", f"{label}: {original!r}"))
        if label == "company" and (original == "IRS" or "Consumer Price Index" in original):
            reasons.append(reason("SOURCE_NON_ORGANIZATION_VALUE", "review", repr(original)))

        context = source_text[max(0, item["original_start"] - 60):item["original_end"] + 60].lower()
        if label == "bank_routing_number" and "account number" in context and "routing" not in context:
            reasons.append(reason("SOURCE_LABEL_CONTEXT_MISMATCH", "reject",
                                  f"account number 被标为 bank_routing_number: {original!r}"))
        if label in TEMPORAL_LABELS and re.fullmatch(r"\d{5}", original) and ("zip" in context or "postal" in context):
            reasons.append(reason("SOURCE_POSTAL_CODE_AS_DATE", "reject", repr(original)))
        if label in TEMPORAL_LABELS and "age" in context and re.fullmatch(r"\d{1,2}-\d{1,2}", original):
            reasons.append(reason("SOURCE_AGE_AS_DATE", "reject", repr(original)))

        if label in TEMPORAL_LABELS:
            has_absolute_year = bool(re.search(r"\d{4}", original))
            has_numeric_date = bool(re.search(r"\d{1,2}[/-]\d{1,2}", original))
            if lowered in TEMPORAL_NOISE_EXACT or (DURATION_RE.search(original) and not has_absolute_year and not has_numeric_date):
                reasons.append(reason("SOURCE_NON_DATE_TEMPORAL", "review",
                                      f"{label}: {original!r}"))
            if lowered in FREQUENCY_TRANSLATIONS and translated is not None:
                accepted = FREQUENCY_TRANSLATIONS[lowered]
                normalized = translated.strip().removesuffix("的")
                if normalized not in accepted:
                    reasons.append(reason("PIPELINE_TEMPORAL_VALUE_MISMATCH", "reject",
                                          f"{original!r} -> {translated!r}"))
            if re.fullmatch(r"\d+", original) and translated is not None:
                target_numbers = re.findall(r"\d+", translated)
                if len(target_numbers) != 1 or int(target_numbers[0]) != int(original):
                    reasons.append(reason("PIPELINE_TEMPORAL_NUMBER_CHANGED", "reject",
                                          f"{original!r} -> {translated!r}"))

    reasons.extend(check_xml_enums(record, trace))
    reasons.extend(check_chinese_amounts(record["text"]))
    reasons.extend(check_mixed_date_order(trace))
    return reasons


def load_trace(root, split):
    traces = {}
    for line in (root / "trace" / f"{split}.jsonl").open(encoding="utf-8"):
        trace = json.loads(line)
        traces[trace["id"]] = trace
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/gretel_finance_zh")
    parser.add_argument("--output", default="data/gretel_finance_zh_audited")
    args = parser.parse_args()
    source = Path(args.input)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝覆盖: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "trace").mkdir(exist_ok=True)

    summary = {"accepted": {}, "rejected": 0, "review": 0, "reasons": {}, "input_total": 0}
    reason_counts = Counter()
    for split in ["train", "test"]:
        traces = load_trace(source, split)
        accepted = 0
        for line in (source / f"clean_{split}.jsonl").open(encoding="utf-8"):
            record = json.loads(line)
            summary["input_total"] += 1
            reasons = audit_record(record, traces[record["id"]])
            if any(x["severity"] == "reject" for x in reasons):
                target = "rejected"
            elif reasons:
                target = "review"
            else:
                target = "accepted"
            if target == "accepted":
                accepted += 1
                with (output / f"{split}.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                with (output / "trace" / f"{split}.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(traces[record["id"]], ensure_ascii=False) + "\n")
            else:
                item = dict(record)
                item["audit_reasons"] = reasons
                with (output / f"{target}.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                summary[target] += 1
                for item_reason in reasons:
                    reason_counts[item_reason["code"]] += 1
        summary["accepted"][split] = accepted
    summary["accepted_total"] = sum(summary["accepted"].values())
    summary["reasons"] = dict(reason_counts.most_common())
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
