"""PII 标签体系与 span 处理（纯 Python，不依赖 torch）。

从 src/pii_dataset.py 抽出，使数据准备脚本能在没装 torch 的环境下复用同一套
标签定义与地址合并逻辑，避免逻辑分叉。

包含两套标签方案：
    openai  —— OpenAI Privacy Filter 9 大类，配合 ai4privacy/pii-masking-300k
               与 ai4privacy/pii-masking-openpii-1.5m
    meddies —— Meddies 9 类临床去标识化标签，配合 Meddies/meddies-pii-mixed
"""

import re
import warnings
from typing import Dict, List, Optional, Tuple

# ai4privacy 的 27 种原始实体标签（用于映射到 9 类）
ENTITY_LABELS_27 = [
    "TIME", "USERNAME", "IDCARD", "SOCIALNUMBER", "LASTNAME1",
    "EMAIL", "DRIVERLICENSE", "PASS", "BOD", "PASSPORT",
    "STREET", "GIVENNAME1", "TEL", "CITY", "STATE",
    "BUILDING", "POSTCODE", "SEX", "IP", "TITLE",
    "COUNTRY", "DATE", "SECADDRESS", "LASTNAME2", "GIVENNAME2",
    "LASTNAME3", "GEOCOORD",
]

# OpenAI Privacy Filter 的 9 大类（官方映射）
ENTITY_LABELS = [
    "ACCOUNT_NUMBER",  # 账号类（idcard, socialnumber, driverlicense, passport）
    "PRIVATE_ADDRESS", # 地址类（building, city, geocoord, postcode, secaddress, street, state, country）
    "PRIVATE_DATE",    # 日期类（date, time, bod）
    "PRIVATE_EMAIL",   # 邮箱（email）
    "PRIVATE_PERSON",  # 人名（givenname1/2, lastname1/2/3, title, username）
    "PRIVATE_PHONE",   # 电话（tel）
    "PRIVATE_URL",     # IP/URL（ip）
    "SECRE*",          # 密钥（pass）
    "OTHER",           # 其他（不在映射表中的类别）
]

# ai4privacy 27 类到 OpenAI 9 类的映射
# 同时兼容 pii-masking-300k（LASTNAME1/GIVENNAME1/TEL/...）
# 与 pii-masking-openpii-1.5m（SURNAME/GIVENNAME/TELEPHONENUM/...）两套命名
MAPPING_27_TO_9 = {
    # ACCOUNT_NUMBER（账号类）
    "IDCARD": "ACCOUNT_NUMBER",
    "SOCIALNUMBER": "ACCOUNT_NUMBER",
    "DRIVERLICENSE": "ACCOUNT_NUMBER",
    "PASSPORT": "ACCOUNT_NUMBER",
    # openpii-1.5m 命名
    "IDCARDNUM": "ACCOUNT_NUMBER",
    "SOCIALNUM": "ACCOUNT_NUMBER",
    "DRIVERLICENSENUM": "ACCOUNT_NUMBER",
    "PASSPORTNUM": "ACCOUNT_NUMBER",
    "CREDITCARDNUMBER": "ACCOUNT_NUMBER",
    "TAXNUM": "ACCOUNT_NUMBER",
    "ACCOUNTNUM": "ACCOUNT_NUMBER",
    # PRIVATE_ADDRESS（地址类）
    "BUILDING": "PRIVATE_ADDRESS",
    "CITY": "PRIVATE_ADDRESS",
    "GEOCOORD": "PRIVATE_ADDRESS",
    "POSTCODE": "PRIVATE_ADDRESS",
    "SECADDRESS": "PRIVATE_ADDRESS",
    "STREET": "PRIVATE_ADDRESS",
    "STATE": "PRIVATE_ADDRESS",
    "COUNTRY": "PRIVATE_ADDRESS",
    # openpii-1.5m 命名
    "BUILDINGNUM": "PRIVATE_ADDRESS",
    "ZIPCODE": "PRIVATE_ADDRESS",
    # PRIVATE_DATE（日期类）
    "DATE": "PRIVATE_DATE",
    "TIME": "PRIVATE_DATE",
    "BOD": "PRIVATE_DATE",
    # PRIVATE_EMAIL（邮箱）
    "EMAIL": "PRIVATE_EMAIL",
    # PRIVATE_PERSON（人名）
    "GIVENNAME1": "PRIVATE_PERSON",
    "GIVENNAME2": "PRIVATE_PERSON",
    "LASTNAME1": "PRIVATE_PERSON",
    "LASTNAME2": "PRIVATE_PERSON",
    "LASTNAME3": "PRIVATE_PERSON",
    "TITLE": "PRIVATE_PERSON",
    "USERNAME": "PRIVATE_PERSON",
    # openpii-1.5m 命名
    "GIVENNAME": "PRIVATE_PERSON",
    "SURNAME": "PRIVATE_PERSON",
    "JOBTITLE": "PRIVATE_PERSON",
    "DOCTORNAME": "PRIVATE_PERSON",
    # PRIVATE_PHONE（电话）
    "TEL": "PRIVATE_PHONE",
    # openpii-1.5m 命名
    "TELEPHONENUM": "PRIVATE_PHONE",
    # PRIVATE_URL（IP/URL）
    "IP": "PRIVATE_URL",
    # openpii-1.5m 命名
    "IPV4": "PRIVATE_URL",
    "URL": "PRIVATE_URL",
    # SECRE*（密钥）
    "PASS": "SECRE*",
    # openpii-1.5m 命名
    "PASSWORD": "SECRE*",
    # OTHER（其他 PII，样本极少）
    "ORGANISATION": "OTHER",
    "AMOUNT": "OTHER",
    "CURRENCY": "OTHER",
    "BANKNAME": "OTHER",
    "ALLERGIES": "OTHER",
    "WEIGHT": "OTHER",
    "MEDICATION": "OTHER",
    # 以下标签不属于 OpenAI 9 类，会被过滤（保持与 300k 实验一致）：
    #   SEX / GENDER / AGE
}

# Meddies 9 类标签体系（医疗临床去标识化）
# 顺序必须与 Meddies/meddies-pii-v2 的 meddies_pii_decode/vocabulary.py 一致：
#   ENTITY_LABELS = tuple(sorted(PII_LABELS))
# 这样 label2id 才能和它的 classifier.pt 权重行对齐。
#
# ⚠️ 坑：Meddies 的文档 / dataset card / 论文 / taxonomy.py 里第 9 类写作 "secre*"
#    （U+002A ASTERISK），但 parquet 数据里的真实 category 是 "secret"
#    （U+0074 LATIN SMALL LETTER T）。两者字节不同，照文档写会静默丢掉这一类
#    全部 span（中文子集占 3.39%）。此处以数据实际值 "secret" 为准。
#    sorted() 后两者位置相同（都排在 private_url 之后、位列第 9），
#    因此 label id 布局与 Meddies v2 一致，加载其 classifier.pt 时权重行仍对齐。
MEDDIES_LABELS = [
    "address",        # 整体地址（含邮编），不拆字段
    "company_name",   # 医院/科室/工作单位等机构名
    "date",           # 日期（不含纯时间 09:30）
    "email_address",
    "human_name",
    "id_number",      # 病案号/身份证/银行卡/驾照/税号/社保/护照，以及 IP-like 标识
    "phone_number",
    "private_url",    # URL
    "secret",         # 密码/密钥/token（数据实际值；官方文档写作 "secre*"）
]

# ai4privacy 原始标签 → Meddies 9 类
# 同时含 identity 映射，使 mixed 医疗数据（label 已是 meddies 命名）可复用同一张表。
MAPPING_27_TO_MEDDIES = {
    # ---- identity：Meddies 原生标签直接透传 ----
    "address": "address",
    "company_name": "company_name",
    "date": "date",
    "email_address": "email_address",
    "human_name": "human_name",
    "id_number": "id_number",
    "phone_number": "phone_number",
    "private_url": "private_url",
    "secret": "secret",   # parquet 数据里的实际值
    "secre*": "secret",   # 官方文档/taxonomy.py 的写法，一并兼容
    # ---- id_number（Meddies 定义含 IP-like identifiers，与旧方案归 PRIVATE_URL 不同）----
    "IDCARD": "id_number", "IDCARDNUM": "id_number",
    "SOCIALNUMBER": "id_number", "SOCIALNUM": "id_number",
    "DRIVERLICENSE": "id_number", "DRIVERLICENSENUM": "id_number",
    "PASSPORT": "id_number", "PASSPORTNUM": "id_number",
    "CREDITCARDNUMBER": "id_number",
    "TAXNUM": "id_number",
    "ACCOUNTNUM": "id_number",
    "IP": "id_number", "IPV4": "id_number",
    # ---- address（字段级碎片，需 merge_address_fragments 合并成整体）----
    "BUILDING": "address", "BUILDINGNUM": "address",
    "CITY": "address", "STATE": "address", "COUNTRY": "address",
    "STREET": "address", "SECADDRESS": "address",
    "POSTCODE": "address", "ZIPCODE": "address",
    "GEOCOORD": "address",
    # ---- date ----
    "DATE": "date", "TIME": "date", "BOD": "date",
    # ---- email_address ----
    "EMAIL": "email_address",
    # ---- human_name ----
    "GIVENNAME": "human_name", "GIVENNAME1": "human_name", "GIVENNAME2": "human_name",
    "SURNAME": "human_name", "LASTNAME1": "human_name",
    "LASTNAME2": "human_name", "LASTNAME3": "human_name",
    "TITLE": "human_name", "JOBTITLE": "human_name",
    "USERNAME": "human_name", "DOCTORNAME": "human_name",
    # ---- phone_number ----
    "TEL": "phone_number", "TELEPHONENUM": "phone_number",
    # ---- private_url ----
    "URL": "private_url",
    # ---- secre*（目标名用数据实际值 secre*）----
    "PASS": "secret", "PASSWORD": "secret",
    # ---- company_name ----
    "ORGANISATION": "company_name", "BANKNAME": "company_name",
    # ---- 以下在 Meddies 体系中无对应类别，返回 None 后被丢弃 ----
    #   AMOUNT / CURRENCY / ALLERGIES / WEIGHT / MEDICATION（旧方案归 OTHER，train_zh 仅 42 个 span）
    #   SEX / GENDER / AGE（旧方案同样过滤）
}

# Gretel Financial PII 的 29 类原生标签（保留金融细分类）。
FINANCIAL_LABELS = [
    "account_pin", "api_key", "bank_routing_number", "bban", "company",
    "credit_card_number", "credit_card_security_code", "customer_id", "date",
    "date_of_birth", "date_time", "driver_license_number", "email", "employee_id",
    "first_name", "iban", "ipv4", "ipv6", "last_name", "local_latlng", "name",
    "passport_number", "password", "phone_number", "ssn", "street_address",
    "swift_bic_code", "time", "user_name",
]

# OpenAI Privacy Filter 的 8 类，顺序用于本项目评估，不影响官方权重。
EIGHT_CLASS_LABELS = [
    "account_number", "private_address", "private_date", "private_email",
    "private_person", "private_phone", "private_url", "secret",
]

# 金融 29 类 -> OpenAI 8 类。company 无对应类别，公平对照时排除。
FINANCIAL_TO_EIGHT = {
    "name": "private_person", "first_name": "private_person",
    "last_name": "private_person", "user_name": "private_person",
    "street_address": "private_address", "local_latlng": "private_address",
    "date": "private_date", "date_of_birth": "private_date",
    "date_time": "private_date", "time": "private_date",
    "email": "private_email", "phone_number": "private_phone",
    "ipv4": "private_url", "ipv6": "private_url",
    "password": "secret", "api_key": "secret", "account_pin": "secret",
    "account_number": "account_number", "bban": "account_number",
    "iban": "account_number", "swift_bic_code": "account_number",
    "bank_routing_number": "account_number", "credit_card_number": "account_number",
    "credit_card_security_code": "account_number", "customer_id": "account_number",
    "driver_license_number": "account_number", "passport_number": "account_number",
    "ssn": "account_number", "employee_id": "account_number",
}

# 金融原生标签 identity + 通用 ai4privacy/openpii 标签 -> 金融标签（用于混训）。
MAPPING_FINANCIAL = {label: label for label in FINANCIAL_LABELS}
MAPPING_FINANCIAL.update({
    "IDCARD": "customer_id", "IDCARDNUM": "customer_id",
    "SOCIALNUMBER": "ssn", "SOCIALNUM": "ssn",
    "DRIVERLICENSE": "driver_license_number", "DRIVERLICENSENUM": "driver_license_number",
    "PASSPORT": "passport_number", "PASSPORTNUM": "passport_number",
    "CREDITCARDNUMBER": "credit_card_number", "TAXNUM": "customer_id",
    "ACCOUNTNUM": "bban", "BUILDING": "street_address",
    "BUILDINGNUM": "street_address", "CITY": "street_address",
    "GEOCOORD": "local_latlng", "POSTCODE": "street_address",
    "ZIPCODE": "street_address", "SECADDRESS": "street_address",
    "STREET": "street_address", "STATE": "street_address", "COUNTRY": "street_address",
    "DATE": "date", "TIME": "time", "BOD": "date_of_birth", "EMAIL": "email",
    "GIVENNAME": "first_name", "GIVENNAME1": "first_name", "GIVENNAME2": "first_name",
    "SURNAME": "last_name", "LASTNAME1": "last_name", "LASTNAME2": "last_name",
    "LASTNAME3": "last_name", "TITLE": "name", "JOBTITLE": "name",
    "DOCTORNAME": "name", "USERNAME": "user_name",
    "TEL": "phone_number", "TELEPHONENUM": "phone_number",
    "IP": "ipv4", "IPV4": "ipv4", "PASS": "password", "PASSWORD": "password",
    "ORGANISATION": "company", "BANKNAME": "company",
    # URL / AMOUNT / CURRENCY / SEX / GENDER / AGE 等无金融原生对应类，丢弃。
})

# 标签方案注册表：配置里的 label_scheme 决定用哪套
LABEL_SCHEMES = {
    "openai": {
        "labels": ENTITY_LABELS,
        "mapping": MAPPING_27_TO_9,
        "desc": "OpenAI Privacy Filter 9 大类（ai4privacy 原始体系）",
    },
    "meddies": {
        "labels": MEDDIES_LABELS,
        "mapping": MAPPING_27_TO_MEDDIES,
        "desc": "Meddies 9 类（临床去标识化，地址为整体 span）",
    },
    "financial": {
        "labels": FINANCIAL_LABELS,
        "mapping": MAPPING_FINANCIAL,
        "desc": "Gretel Financial 29 类原生金融标签",
    },
}


# ---- OpenAI Privacy Filter 的 8 类体系（外部模型对照实验专用）----
# openai/privacy-filter 的 id2label 是 8 类 BIOES（33 个标签），没有本项目的 OTHER。
# 与官方模型做同口径对比时，需把本项目/Meddies 的标签映射到这 8 类。
#
# ⚠️ SECRE* 的末字符是 U+002A 星号（ASTERISK），不是 U+0054 字母 T。
# 两者在部分显示层渲染得几乎无法区分，曾因此写错：
# scripts/finetune_openai_privacy_filter.py 里的 NINE_TO_EIGHT 曾写成 "SECRET"，
# 与 ENTITY_LABELS 的 "SECRE*" 永不匹配，导致 secret 类 span 被**静默丢弃**
# （不报错，只是该类从未参与训练/评测）。故此处用 chr(0x2A) 显式构造，
# 不再手写字面量；两个脚本都从这里 import，避免第二份实现再次跑偏。
_SECRE_STAR = "SECRE" + chr(0x2A)

NINE_TO_EIGHT = {
    "ACCOUNT_NUMBER": "account_number",
    "PRIVATE_ADDRESS": "private_address",
    "PRIVATE_DATE": "private_date",
    "PRIVATE_EMAIL": "private_email",
    "PRIVATE_PERSON": "private_person",
    "PRIVATE_PHONE": "private_phone",
    "PRIVATE_URL": "private_url",
    _SECRE_STAR: "secret",
    # OTHER 无对应 -> 故意不在表中，映射时被丢弃
}

# Meddies 9 类 -> OpenAI 8 类：去掉 company_name 后与 OpenAI 8 类语义一一对应
# （private_url / secret 两边同名）。company_name 无对应，与 NINE_TO_EIGHT 排除
# OTHER 同理直接丢弃 —— 两个模型都不预测它，排除对双方公平，但会在报告里
# 丢掉约 2.08% 的医疗 span，必须注明。
MEDDIES_TO_EIGHT = {
    "address": "private_address",
    "date": "private_date",
    "email_address": "private_email",
    "human_name": "private_person",
    "id_number": "account_number",
    "phone_number": "private_phone",
    "private_url": "private_url",
    "secret": "secret",
    "secre" + chr(0x2A): "secret",   # 官方文档/taxonomy 的写法，一并兼容
    # company_name 故意不在表中 -> 被丢弃
}

# 各方案的标签名特征，用于 label_scheme="auto" 自动识别（三套命名风格互不重叠）
_SCHEME_MARKERS = {
    "meddies": {"address", "human_name", "id_number", "email_address",
                "phone_number", "company_name"},
    "openai9": {"PRIVATE_PERSON", "ACCOUNT_NUMBER", "PRIVATE_ADDRESS",
                "PRIVATE_PHONE", _SECRE_STAR},
    "ai4privacy27": {"GIVENNAME", "SURNAME", "TELEPHONENUM", "IDCARDNUM",
                     "CITY", "STREET", "BUILDINGNUM", "ZIPCODE"},
    "financial": {"company", "street_address", "bban", "employee_id",
                  "credit_card_security_code", "local_latlng"},
}


def detect_scheme(privacy_masks: list) -> str:
    """从数据的标签名自动识别所属方案。

    三套命名风格互不重叠（meddies 全小写下划线、openai9 全大写、
    ai4privacy27 首字母大写驼峰），因此可靠区分。

    Args:
        privacy_masks: 每条样本的 privacy_mask，即 [[{"label": ...}, ...], ...]

    Returns:
        "meddies" / "openai9" / "ai4privacy27"

    Raises:
        ValueError: 一个特征标签都没命中时（此时必须显式指定，不能猜）
    """
    seen = set()
    for mask in privacy_masks:
        for m in mask or []:
            seen.add(m["label"])
    scores = {k: len(seen & v) for k, v in _SCHEME_MARKERS.items()}
    best = max(scores, key=lambda k: scores[k])
    if scores[best] == 0:
        raise ValueError(
            f"无法识别标签方案，数据里出现的标签：{sorted(seen)[:20]}\n"
            f"请显式指定 label_scheme（ai4privacy27 / openai9 / meddies / financial）"
        )
    return best


def to_eight_class_mask(privacy_mask: list, scheme: str = "ai4privacy27") -> list:
    """把 privacy_mask 映射到 OpenAI Privacy Filter 的 8 类，丢弃无法映射的类别。

    与官方模型做同口径对比时使用。**训练与评测必须传同一个 scheme**，
    否则真值口径不一致，指标没有意义。

    Args:
        privacy_mask: [{"label", "start", "end", "value"}, ...]
        scheme: 输入标签所属方案
            ai4privacy27 —— ai4privacy 原始 27 类（GIVENNAME/CITY/...），走两级映射
            openai9      —— 本项目 9 大类（PRIVATE_PERSON/...）
            meddies      —— Meddies 9 类（human_name/address/...，医疗数据）

    Returns:
        映射后的 mask 列表；无法映射的类别（OTHER / company_name）被丢弃。
    """
    out = []
    for m in privacy_mask or []:
        lab = m["label"]
        if scheme == "meddies":
            eight = MEDDIES_TO_EIGHT.get(lab)
        elif scheme == "financial":
            eight = FINANCIAL_TO_EIGHT.get(lab)
        elif scheme == "openai9":
            eight = NINE_TO_EIGHT.get(lab)
        elif scheme == "ai4privacy27":
            nine = MAPPING_27_TO_9.get(lab)          # 两级映射：27 -> 9 -> 8
            eight = NINE_TO_EIGHT.get(nine) if nine else None
        else:
            raise ValueError(
                f"未知 scheme: {scheme!r}，可选 ai4privacy27 / openai9 / meddies / financial")
        if eight:
            out.append({
                "label": eight,
                "start": m["start"],
                "end": m["end"],
                "value": m.get("value", ""),
            })
    return out


def project_token_labels_to_eight(labels: list, id2label: dict, scheme: str = "financial") -> list:
    """把模型解码后的 token 标签 ID 投影到 OpenAI 8 类，无法映射的实体变为 O。"""
    if scheme != "financial":
        raise ValueError("目前仅支持 financial 标签的 token 级 8 类投影")
    eight_label2id, _ = build_label_map(EIGHT_CLASS_LABELS)
    projected = []
    for label_id in labels:
        label = id2label.get(int(label_id), "O")
        if label == "O" or "-" not in label:
            projected.append(0)
            continue
        prefix, entity = label.split("-", 1)
        eight = FINANCIAL_TO_EIGHT.get(entity)
        projected.append(eight_label2id[f"{prefix}-{eight}"] if eight else 0)
    return projected


def get_label_scheme(name: str = "openai") -> Tuple[List[str], Dict[str, str]]:
    """按方案名取 (实体标签列表, 原始标签映射表)。"""
    if name not in LABEL_SCHEMES:
        raise ValueError(f"未知 label_scheme: {name!r}，可选 {list(LABEL_SCHEMES)}")
    s = LABEL_SCHEMES[name]
    return s["labels"], s["mapping"]


# ---- 地址碎片合并 ----
# ai4privacy/openpii 把地址拆成 CITY/STREET/BUILDINGNUM/ZIPCODE 等字段级碎片，
# 而 Meddies 的 address 是整体 span。混训前必须把碎片合并，否则口径打架。
#
# 合并判据用「间隔文本是否全为地址连接成分」，不用字符数阈值 ——
# 实测 train_zh 相邻碎片间隔文本 TOP30 全是：' ' '的' '，邮编 ' '，' '' '号'
# ' 路 ' '、' '路' '号，' '，城市 ' ' 市 ' '街' '，位于 ' 等连接成分。
_ADDR_CONNECTOR_RE = re.compile(
    r"[\s，,、。;；:：\-—_（）()\[\]【】\"'’‘“”]+"
    r"|邮编|邮政编码|城市|位于|地址|住址|所在|地区|区域|和|与|及|为|是"
    r"|的|号|路|街|区|市|省|县|镇|乡|村|道|巷|弄|栋|幢|座|单元|层|楼|室|号楼"
)

# 字段边界标记：出现这些说明间隔跨到了另一个字段，两个地址属于不同实体，不可合并。
# 例如 Meddies 出院小结的 "- **家庭住址**: A  \n- **单位地址**: B"，A 与 B 是两个地址。
_FIELD_BOUNDARY_RE = re.compile(r"\*\*|[:：]|##|\n\s*-\s|\|")


def merge_address_fragments(
    privacy_mask: List[Dict],
    text: str,
    address_label: str = "address",
    max_gap: int = 16,
) -> List[Dict]:
    """把相邻的地址碎片 span 合并成整体 address span。

    仅合并「间隔文本完全由地址连接成分构成、不含字段边界标记、且间隔 <= max_gap」
    的相邻碎片，这样能正确区分同一地址的字段碎片与文中相邻的两个不同地址。

    对本身已是整体 span 的数据（如 Meddies mixed）是幂等的：单个 address 直接返回，
    相邻的整体 address 因间隔含 `**`/`:` 等字段标记而不会被误合并。

    Args:
        privacy_mask: [{"label","start","end","value"}, ...]，label 需已是目标体系命名
        text: 原始文本（用于取间隔内容）
        address_label: 目标地址标签名
        max_gap: 允许的最大间隔字符数

    Returns:
        合并后的 privacy_mask（其他类别原样保留，按 start 排序）
    """
    addrs = sorted(
        [m for m in privacy_mask if m["label"] == address_label],
        key=lambda m: m["start"],
    )
    others = [m for m in privacy_mask if m["label"] != address_label]
    if len(addrs) < 2:
        return others + addrs

    merged = [dict(addrs[0])]
    for cur in addrs[1:]:
        last = merged[-1]
        gap_len = cur["start"] - last["end"]
        gap_text = text[last["end"]:cur["start"]] if 0 <= gap_len else ""
        # 三个条件同时满足才合并：间隔非负且不超长、不含字段边界标记、
        # 去掉地址连接成分后为空
        if (0 <= gap_len <= max_gap
                and not _FIELD_BOUNDARY_RE.search(gap_text)
                and not _ADDR_CONNECTOR_RE.sub("", gap_text)):
            last["end"] = cur["end"]
            last["value"] = text[last["start"]:last["end"]]
        else:
            merged.append(dict(cur))
    return others + sorted(merged, key=lambda m: m["start"])


def merge_adjacent_spans(
    privacy_mask: List[Dict],
    text: str,
    max_gap: int = 0,
) -> Tuple[List[Dict], int]:
    """合并紧邻（或重叠）的同类 span，消除 BIOES 非法转移。

    必要性（实测复现）：ai4privacy/openpii 把人名拆成 TITLE+GIVENNAME 等字段级
    span，两者 gap=0 紧邻。若某个 token 正好横跨这两个 span 的边界
    （如 'Mr.'[19,22) + 'Fatian'[22,28) 被切成 'Mr'(19,21) '.Fat'(21,25) 'ian'(25,28)），
    char_span_to_token_labels 按 span 长度降序标注时，短 span 会覆盖长 span 已写的
    那个跨界 token，产生 "E 后接 E" 或 "E 后接 I" 的非法序列。

    后果：训练标签落在约束 Viterbi 的合法空间之外（推理时永远无法产生该序列），
    且这些 span 在评测中必然同时计为 FP 与 FN。

    合并后语义也更正确：'Mr.'+'Fatian' 本就是一个人名实体，与 Meddies 的
    human_name 整体 span 口径一致。

    Args:
        privacy_mask: label 需已是目标体系命名
        text: 原始文本，用于重算合并后的 value
        max_gap: 允许的最大间隔字符数。默认 0 表示只合并严格紧邻/重叠的 span，
            最保守、不会误并相邻的不同实体。

    Returns:
        (合并后的 privacy_mask 按 start 排序, 被合并掉的 span 数)
    """
    if len(privacy_mask) < 2:
        return list(privacy_mask), 0

    ordered = sorted(privacy_mask, key=lambda m: (m["start"], m["end"]))
    merged: List[Dict] = []
    n_merged = 0
    for cur in ordered:
        cur = dict(cur)
        if merged:
            last = merged[-1]
            if (last["label"] == cur["label"]
                    and cur["start"] - last["end"] <= max_gap):
                last["end"] = max(last["end"], cur["end"])
                last["value"] = text[last["start"]:last["end"]]
                n_merged += 1
                continue
        merged.append(cur)
    return merged, n_merged


# BIOES 标签体系：O + N 类 × 4 (B/I/E/S)
def build_label_map(entity_labels: Optional[List[str]] = None) -> Tuple[Dict[str, int], Dict[int, str]]:
    """构建标签映射。

    Args:
        entity_labels: 实体标签列表（默认用全局 ENTITY_LABELS）

    Returns:
        label2id: {"O": 0, "B-TIME": 1, "I-TIME": 2, "E-TIME": 3, "S-TIME": 4, ...}
        id2label: 反向映射
    """
    if entity_labels is None:
        entity_labels = ENTITY_LABELS

    if len(set(entity_labels)) != len(entity_labels):
        raise ValueError("实体标签不能重复，否则 BIOES ID 不连续")

    label2id = {"O": 0}
    idx = 1
    for entity in entity_labels:
        for prefix in ["B", "I", "E", "S"]:
            label2id[f"{prefix}-{entity}"] = idx
            idx += 1
    id2label = {v: k for k, v in label2id.items()}
    return label2id, id2label


def map_27_to_9(label: str) -> Optional[str]:
    """把 27 类标签映射到 OpenAI 9 大类。

    Args:
        label: 27 类标签（如 "GIVENNAME1"）

    Returns:
        9 类标签（如 "PRIVATE_PERSON"），如果不在映射表中返回 None
    """
    return MAPPING_27_TO_9.get(label)


# 默认（openai 方案）的全局标签映射，供未显式传 label2id 的调用方使用
LABEL2ID, ID2LABEL = build_label_map()
NUM_LABELS = len(LABEL2ID)  # 37 (9类 × 4 BIOES + O)


def char_span_to_token_labels(
    text: str,
    privacy_mask: List[Dict],
    tokenizer,
    max_length: int = 512,
    label2id: Optional[Dict[str, int]] = None,
    entity_mapping: Optional[Dict[str, str]] = None,
) -> Tuple[List[int], List[int], List[int]]:
    """把字符级 PII span 转成 token 级 BIOES 标签。

    不依赖 torch（只用 tokenizer 与 list），因此可在仅装 transformers 的
    环境下做数据链路的离线校验。

    Args:
        text: 原始文本
        privacy_mask: [{"value": "...", "start": int, "end": int, "label": "..."}, ...]
        tokenizer: 分词器（需支持 return_offsets_mapping）
        max_length: 最大 token 长度
        label2id: 标签映射（默认用 openai 方案的全局 LABEL2ID）
        entity_mapping: 原始标签到目标体系的映射；None 表示 privacy_mask 里的
            label 已是目标体系命名，直接透传

    Returns:
        input_ids: [seq_len]
        labels: [seq_len]，BIOES 标签 ID（-100 表示忽略）
        attention_mask: [seq_len]
    """
    if label2id is None:
        label2id = LABEL2ID
    # 用 offset_mapping 对齐字符和 token
    encoding = tokenizer(
        text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    input_ids = encoding["input_ids"]
    offset_mapping = encoding["offset_mapping"]

    # 初始化所有 token 为 O。
    labels = [label2id["O"]] * len(input_ids)

    # 先计算每个实体的 token 范围，再处理共享 token 的冲突，禁止静默覆盖。
    # 无冲突时与原有 BIOES 行为完全一致。
    spans = sorted(
        privacy_mask,
        key=lambda x: (-(x["end"] - x["start"]), x["start"], x["end"], x["label"]),
    )
    token_spans = []
    for order, span in enumerate(spans):
        start_char, end_char = span["start"], span["end"]
        entity = span["label"]
        if entity_mapping is not None:
            entity = entity_mapping.get(entity, entity)
            if entity is None:
                continue
        if f"B-{entity}" not in label2id:
            continue

        token_start = token_end = None
        for i, (token_start_char, token_end_char) in enumerate(offset_mapping):
            if token_end_char > start_char and token_start_char < end_char:
                if token_start is None:
                    token_start = i
                token_end = i
        if token_start is None:
            continue
        token_spans.append({
            "token_start": token_start, "token_end": token_end,
            "entity": entity, "order": order,
        })

    # 按 token 位置构造有重叠的连通分量；共享至少一个 token 才属于同一组。
    token_spans.sort(key=lambda x: (x["token_start"], x["token_end"], x["order"]))
    groups, current, current_end = [], [], -1
    for item in token_spans:
        if current and item["token_start"] > current_end:
            groups.append(current)
            current, current_end = [], -1
        current.append(item)
        current_end = max(current_end, item["token_end"])
    if current:
        groups.append(current)

    def assign(start, end, entity):
        if start == end:
            labels[start] = label2id[f"S-{entity}"]
        else:
            labels[start] = label2id[f"B-{entity}"]
            for i in range(start + 1, end):
                labels[i] = label2id[f"I-{entity}"]
            labels[end] = label2id[f"E-{entity}"]

    conflict_groups = merged_spans = dropped_spans = 0
    for group in groups:
        if len(group) > 1:
            conflict_groups += 1
        entities = {x["entity"] for x in group}
        if len(entities) == 1:
            # 同类相邻/重叠实体共享 token 时，用覆盖全部 token 的合法 BIOES 表示。
            start = min(x["token_start"] for x in group)
            end = max(x["token_end"] for x in group)
            entity = group[0]["entity"]
            merged_spans += len(group) - 1
        else:
            # 一个 token 无法同时表示多个异类实体，确定性保留最长字符 span。
            chosen = min(group, key=lambda x: x["order"])
            start, end, entity = chosen["token_start"], chosen["token_end"], chosen["entity"]
            dropped_spans += len(group) - 1
        assign(start, end, entity)

    if conflict_groups:
        warnings.warn(
            f"检测到 {conflict_groups} 组 BIOES token 冲突；"
            f"同类合并 {merged_spans} 个 span，异类丢弃 {dropped_spans} 个 span",
            UserWarning,
        )

    # 特殊 token（<|im_start|>、<|im_end|> 等）不计算 loss
    special_token_ids = set(tokenizer.all_special_ids)
    for i, token_id in enumerate(input_ids):
        if token_id in special_token_ids:
            labels[i] = -100

    attention_mask = [1] * len(input_ids)

    return input_ids, labels, attention_mask


def labels_to_char_spans(pred_labels: list, id2label: dict,
                          offset_mapping: list, text: str) -> list:
    """把 token 级标签序列合并成字符级 span。

    合并规则与 src.pii_infer.viterbi_decode 保持一致，
    但直接复用已有的 pred_labels，避免为了拿 span 再跑一次模型。
    """
    labels = [id2label.get(i, "O") for i in pred_labels]
    token_spans = []
    current_span = None

    for i, label in enumerate(labels):
        if i < len(offset_mapping) and offset_mapping[i][0] == offset_mapping[i][1]:
            if current_span:
                token_spans.append(current_span)
                current_span = None
            continue
        if label == "O" or label == "-100":
            if current_span:
                token_spans.append(current_span)
                current_span = None
            continue

        if "-" in label:
            prefix, entity = label.split("-", 1)
        else:
            prefix, entity = "O", label

        if prefix == "B":
            if current_span:
                token_spans.append(current_span)
            current_span = {"start": i, "end": i, "label": entity}
        elif prefix == "I":
            if current_span and current_span["label"] == entity:
                current_span["end"] = i
            else:
                if current_span:
                    token_spans.append(current_span)
                current_span = {"start": i, "end": i, "label": entity}
        elif prefix == "E":
            if current_span and current_span["label"] == entity:
                current_span["end"] = i
                token_spans.append(current_span)
                current_span = None
            else:
                token_spans.append({"start": i, "end": i, "label": entity})
        elif prefix == "S":
            if current_span:
                token_spans.append(current_span)
                current_span = None
            token_spans.append({"start": i, "end": i, "label": entity})

    if current_span:
        token_spans.append(current_span)

    char_spans = []
    for span in token_spans:
        s, e = span["start"], span["end"]
        if s < len(offset_mapping) and e < len(offset_mapping):
            cs, ce = offset_mapping[s][0], offset_mapping[e][1]
            if cs < 0 or ce > len(text) or cs >= ce:
                continue

            # 去掉首尾空白字符。
            # BPE 类 tokenizer（tiktoken、Qwen 等）会把前导空格并入 token，
            # 例如 " CHAVA.358139.CA.411" 是一个 token，转成字符级 span 时
            # 起点会比真实实体早 1 个字符。严格边界匹配下这会判为错误，
            # 实测可使 span F1 被低估 30+ 个点。
            while cs < ce and text[cs].isspace():
                cs += 1
            while ce > cs and text[ce - 1].isspace():
                ce -= 1
            if cs >= ce:
                continue

            char_spans.append({
                "start": cs,
                "end": ce,
                "label": span["label"],
                "text": text[cs:ce],
            })
    return char_spans


# 向后兼容别名：既有代码（pii_eval / pii_train）以 _labels_to_char_spans 引用
_labels_to_char_spans = labels_to_char_spans
