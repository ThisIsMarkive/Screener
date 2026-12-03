"""주식의 총수 현황(stockTotqySttus) → 유통 주식 수.

시가총액 = Σ(주식 종류별 종가 × (발행주식 수 − 자기주식 수)). 주식 수는 기준일(as_of) 이전에
접수된 가장 최근 정기보고서에서 가져온다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date

from screener.data.dart.client import DartClient
from screener.data.dart.financials import filed_at_from_rcept_no, parse_amount

REPORT_LABEL = {"11013": "1분기보고서", "11012": "반기보고서", "11014": "3분기보고서", "11011": "사업보고서"}
COMMON_LABELS = ("보통주",)
PREFERRED_LABELS = ("우선주", "종류주")


@dataclass(frozen=True)
class ShareCount:
    """주식 수(주).

    Attributes:
        common_outstanding: 보통주 발행 − 자기주식.
        preferred_outstanding: 우선주·종류주 발행 − 자기주식(없으면 0).
        common_issued, common_treasury, preferred_issued, preferred_treasury: 원자료.
        as_of: 주식 수 기준일(보고서 결산기준일, stlm_dt).
        report: 보고서 구분(예: "2026 3분기보고서").
        rcept_no, filed_at, fetched_at: 출처.
        skipped: 더 최근이지만 쓰지 못한 보고서와 이유(예: 분기보고서 주식총수 표 미기재).
    """

    common_outstanding: float
    preferred_outstanding: float
    common_issued: float
    common_treasury: float
    preferred_issued: float
    preferred_treasury: float
    as_of: str
    report: str
    rcept_no: str
    filed_at: str
    fetched_at: str
    source: str = "dart"
    skipped: tuple[str, ...] = ()


def parse_share_rows(rows: Sequence[dict], report: str, fetched_at: str) -> ShareCount:
    """stockTotqySttus 응답 행 → ShareCount.

    Raises:
        ValueError: 보통주 행이 없거나 발행주식 수를 읽을 수 없을 때.
    """
    common = [r for r in rows if str(r.get("se", "")).strip() in COMMON_LABELS]
    if not common or parse_amount(common[0].get("istc_totqy")) is None:
        raise ValueError(f"{report}: 보통주 발행주식 수 없음")
    pref = [r for r in rows if str(r.get("se", "")).strip() in PREFERRED_LABELS]

    def num(r: dict, key: str) -> float:
        return parse_amount(r.get(key)) or 0.0

    c_issued, c_treas = num(common[0], "istc_totqy"), num(common[0], "tesstk_co")
    p_issued = sum(num(r, "istc_totqy") for r in pref)
    p_treas = sum(num(r, "tesstk_co") for r in pref)
    rcept_no = str(common[0].get("rcept_no", ""))
    return ShareCount(
        common_outstanding=c_issued - c_treas,
        preferred_outstanding=p_issued - p_treas,
        common_issued=c_issued,
        common_treasury=c_treas,
        preferred_issued=p_issued,
        preferred_treasury=p_treas,
        as_of=str(common[0].get("stlm_dt", "")),
        report=report,
        rcept_no=rcept_no,
        filed_at=filed_at_from_rcept_no(rcept_no),
        fetched_at=fetched_at,
    )


def _candidate_reports(as_of: date) -> list[tuple[int, str]]:
    """기준일에서 가까운 순서의 (사업연도, 보고서 코드) 후보."""
    y = as_of.year
    return [(y, "11014"), (y, "11012"), (y, "11013"), (y - 1, "11011"), (y - 1, "11014")]


def latest_share_count(client: DartClient, corp_code: str, as_of: date) -> ShareCount | None:
    """기준일 이전에 접수된 가장 최근 정기보고서의 주식 수. 없으면 None.

    분기보고서는 주식총수 표를 비워 두는 회사가 많다(합계·비고 행만 있음). 그런 보고서는
    건너뛰고 다음 후보를 쓰며, 건너뛴 보고서를 ``skipped``에 남긴다.
    """
    skipped: list[str] = []
    for year, code in _candidate_reports(as_of):
        label = f"{year} {REPORT_LABEL[code]}"
        body = client.get_json("stockTotqySttus", {"corp_code": corp_code, "bsns_year": str(year), "reprt_code": code})
        if body is None or not body.get("list"):
            skipped.append(f"{label}: 없음")
            continue
        try:
            sc = parse_share_rows(body["list"], label, str(body.get("_fetched_at", "")))
        except ValueError:
            skipped.append(f"{label}: 주식총수 표 미기재")
            continue
        if date.fromisoformat(sc.filed_at) > as_of:
            skipped.append(f"{label}: 기준일 뒤 접수({sc.filed_at})")
            continue
        return replace(sc, skipped=tuple(skipped))
    return None
