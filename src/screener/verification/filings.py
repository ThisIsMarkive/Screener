"""공시 원문 대조.

DART OpenAPI(XBRL)로 수집해 스크리닝에 쓴 값을 사업보고서 본문 "III. 재무에 관한 사항"의 재무제표 표와 대조한다.
- 연결 회사는 "2. 연결재무제표"의 연결 재무상태표·연결 (포괄)손익계산서, 별도만 있는 회사는 "4. 재무제표".
- 항목: 매출, 영업이익, 지배주주 순이익, 지배주주 자본(기말·기초), 총자산(기말). 당기 열(첫 금액 열)을 읽고,
  기초 자본은 같은 행의 전기 열(두 번째 금액 열)을 읽는다(ROE가 평균 자본을 쓰므로).
- 표 단위(원·천원·백만원)를 읽어 원으로 바꾸고, 단위 반올림 범위(단위의 절반) 안이면 일치로 본다.
- 원문에서 읽은 행은 인용문으로 함께 남긴다(사람이 다시 확인할 수 있게).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from screener.data.dart.documents import _TITLE, _clean, _lines, squash

ITEMS: tuple[tuple[str, str], ...] = (
    ("revenue", "매출"),
    ("operating_income", "영업이익"),
    ("net_income_owner", "지배주주 순이익"),
    ("equity_owner", "지배주주 자본(기말)"),
    ("equity_owner_prior", "지배주주 자본(기초)"),
    ("total_assets", "총자산(기말)"),
)
UNITS = {"원": 1.0, "천원": 1e3, "백만원": 1e6, "억원": 1e8}
_PREFIX = re.compile(r"^(?:[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+|[IVX]+(?=\.)|\d+|\(\d+\)|[가-하](?=\.))[\.\s]*")
_AMOUNT = re.compile(r"^\(?-?[\d,]+\)?$")


@dataclass(frozen=True)
class StatementTable:
    """원문 재무제표 표 하나."""

    title: str
    lines: tuple[str, ...]
    unit: float
    unit_label: str


@dataclass(frozen=True)
class FilingValue:
    """원문에서 읽은 값."""

    item: str
    value: float | None
    row: str | None
    table: str | None
    rule: str


@dataclass(frozen=True)
class FilingCheck:
    """항목 하나의 대조 결과."""

    ticker: str
    name: str
    rcept_no: str
    consolidation: str
    item: str
    label: str
    collected: float | None
    filing: float | None
    unit_label: str
    status: str
    note: str
    row: str | None
    table: str | None


_NOTE_REF = re.compile(r"\(주[\d,\s]*\)")


def _label(line: str) -> str:
    """행 이름: 공백·번호(Ⅰ., 1., (1))·주석 참조((주7,37))를 뗀다."""
    head = line.split(" | ")[0]
    return _PREFIX.sub("", _NOTE_REF.sub("", squash(head)))


def parse_amount(cell: str) -> float | None:
    """표 셀 금액. 괄호·마이너스는 음수, '-'는 0, 금액이 아니면 None."""
    c = cell.strip().replace(" ", "")
    if c in ("-", "−", "–"):
        return 0.0
    if not _AMOUNT.match(c):
        return None
    neg = c.startswith("(") or c.startswith("-")
    v = float(c.strip("()").lstrip("-").replace(",", ""))
    return -v if neg else v


def nth_amount(line: str, n: int = 0) -> float | None:
    """행의 n번째 금액 셀(0: 당기, 1: 전기)."""
    vals = [v for v in (parse_amount(c) for c in line.split(" | ")[1:]) if v is not None]
    return vals[n] if len(vals) > n else None


def first_amount(line: str) -> float | None:
    """행의 첫 금액 셀(당기 열)."""
    return nth_amount(line, 0)


def _unit(lines: Sequence[str]) -> tuple[float, str]:
    for ln in lines[:12]:
        m = re.search(r"단위\s*[:：]?\s*(백만원|천원|억원|원)", ln.replace(" ", " "))
        if m:
            return UNITS[m.group(1)], m.group(1)
    return 1.0, "원(표기 없음)"


def statement_tables(xml: str, consolidated: bool) -> dict[str, StatementTable]:
    """'III. 재무에 관한 사항'의 재무상태표(bs)와 손익계산서(is). 손익계산서와 포괄손익계산서가 따로 있으면
    손익계산서를 쓴다(순이익 귀속이 그 표에 있음)."""
    titles = [(m.start(), _clean(m.group(1))) for m in _TITLE.finditer(xml)]
    start = next((i for i, (_, t) in enumerate(titles) if "재무에관한사항" in squash(t)), 0)
    found: dict[str, tuple[int, str]] = {}
    for i in range(start, len(titles)):
        t = squash(titles[i][1])
        if "주석" in t or ("연결" in t) != consolidated:
            continue
        if "재무상태표" in t and "bs" not in found:
            found["bs"] = (i, titles[i][1])
        elif "손익계산서" in t and "포괄" not in t:
            found["is"] = (i, titles[i][1])  # 별도 손익계산서가 있으면 우선
        elif "포괄손익계산서" in t and "is" not in found:
            found["is"] = (i, titles[i][1])
        if "bs" in found and "is" in found and "포괄" not in squash(found["is"][1]):
            break
        if "bs" in found and "is" in found and i > found["is"][0] + 1:
            break
    out = {}
    for kind, (i, title) in found.items():
        end = titles[i + 1][0] if i + 1 < len(titles) else len(xml)
        lines = tuple(_lines(xml[titles[i][0]:end]))
        unit, label = _unit(lines)
        out[kind] = StatementTable(title, lines, unit, label)
    return out


def _find(lines: Sequence[str], match: Callable[[str], bool], after: Callable[[str], bool] | None = None
          ) -> str | None:
    started = after is None
    for ln in lines:
        if not started:
            started = after(_label(ln)) if after else True
            if not started:
                continue
            if first_amount(ln) is None:
                continue
        if match(_label(ln)) and first_amount(ln) is not None:
            return ln
    return None


_OWNER = re.compile(r"^(지배기업|지배회사|지배주주|지배기업주주|지배기업의소유주|지배기업소유주|지배기업의주주)")


def _is_owner(lab: str) -> bool:
    return bool(_OWNER.match(lab)) and "비지배" not in lab


def read_filing_values(tables: Mapping[str, StatementTable], consolidated: bool) -> dict[str, FilingValue]:
    """원문 표에서 다섯 항목을 읽는다(규칙은 결과의 rule에 기록)."""
    bs, is_ = tables.get("bs"), tables.get("is")
    out: dict[str, FilingValue] = {}

    def put(item: str, t: StatementTable | None, row: str | None, rule: str, col: int = 0) -> None:
        a = nth_amount(row, col) if row is not None else None
        v = a * t.unit if (t is not None and a is not None) else None
        out[item] = FilingValue(item, v, row, t.title if t else None, rule)

    rev_labels = ("수익(매출액)", "매출액", "매출", "영업수익", "수익", "매출액(영업수익)", "영업수익(매출액)")
    put("revenue", is_, _find(is_.lines, lambda x: x in rev_labels) if is_ else None,
        "손익계산서에서 매출액·수익(매출액)·영업수익 행 중 첫 행")
    put("operating_income", is_, _find(is_.lines, lambda x: x.startswith(("영업이익", "영업손실", "영업손익"))
                                       ) if is_ else None, "영업이익(손실)·영업손익 첫 행")
    if consolidated:
        row = _find(is_.lines, _is_owner, after=lambda x: "당기순이익" in x or "당기순손익" in x
                    or "당기순손실" in x) if is_ else None
        put("net_income_owner", is_, row, "당기순이익 행 아래 첫 지배기업 귀속 행")
        put("equity_owner", bs, _find(bs.lines, _is_owner) if bs else None, "재무상태표 지배기업 소유주 귀속 자본 행")
    else:
        put("net_income_owner", is_, _find(is_.lines, lambda x: x.startswith("당기순이익") or x.startswith("당기순손실")
                                           or x.startswith("당기순손익")) if is_ else None,
            "별도: 당기순이익(손실) 첫 행(지배주주 구분 없음)")
        put("equity_owner", bs, _find(bs.lines, lambda x: x == "자본총계") if bs else None,
            "별도: 자본총계(지배주주 구분 없음)")
    eq = out["equity_owner"]
    put("equity_owner_prior", bs, eq.row, eq.rule + "의 전기 열", col=1)
    put("total_assets", bs, _find(bs.lines, lambda x: x == "자산총계") if bs else None, "자산총계 행")
    return out


def compare(collected: float | None, filing: FilingValue, unit: float) -> tuple[str, str]:
    """(상태, 설명). 단위 반올림(단위의 절반) 안이면 일치."""
    if filing.value is None:
        return "원문 미확인", "원문 표에서 행을 찾지 못함"
    if collected is None:
        return "수집값 없음", "DART 수집값 없음"
    diff = collected - filing.value
    if abs(diff) <= unit / 2 + 1e-6:
        return "일치", "" if diff == 0 else f"단위 반올림 차이 {diff:,.0f}원"
    return "불일치", f"차이 {diff:,.0f}원({diff / filing.value:+.2%})" if filing.value else f"차이 {diff:,.0f}원"
