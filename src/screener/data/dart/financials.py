"""DART 단일회사 전체 재무제표(fnlttSinglAcntAll) 수집과 표준 항목 정규화.

- 연결(CFS)을 우선하고, 연결재무제표가 없으면 별도(OFS)로 대체한 뒤 대체 사실을 기록한다.
- 공시 접수일(filed_at)은 접수번호(rcept_no) 앞 8자리다.
- 매핑에 실패한 항목은 0으로 채우지 않고 ``missing``에 남긴다.
- 전기(prior) 값은 당기 보고서에 실린 비교 표시 금액이다(재작성됐을 수 있음). 기초 잔액으로만 쓴다.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from screener.data.account_map import AccountMap, FieldSpec, normalize_name
from screener.data.dart.client import DartClient

ANNUAL_REPORT = "11011"
"""사업보고서 보고서 코드."""

Consolidation = Literal["연결", "별도"]
Period = Literal["current", "prior"]
_AMOUNT_COL: Mapping[Period, str] = {"current": "thstrm_amount", "prior": "frmtrm_amount"}
_FS_LABEL: Mapping[str, Consolidation] = {"CFS": "연결", "OFS": "별도"}

FRAME_COLUMNS = [
    "field", "period", "value", "period_end", "fiscal_year", "filed_at", "fetched_at",
    "rcept_no", "reprt_code", "currency", "consolidation", "owner_basis", "source",
    "account_id", "account_nm", "sj_div", "matched_by",
]


@dataclass(frozen=True)
class RawStatement:
    """DART 원응답 한 건(한 회사·한 사업연도·한 재무제표 구분)."""

    corp_code: str
    fiscal_year: int
    reprt_code: str
    fs_div: str
    rcept_no: str
    filed_at: str
    fetched_at: str
    rows: tuple[Mapping[str, Any], ...]
    fallback_reason: str | None = None

    @property
    def consolidation(self) -> Consolidation:
        """연결/별도."""
        return _FS_LABEL[self.fs_div]


@dataclass(frozen=True)
class NormalizedStatement:
    """표준 항목으로 정리한 재무제표.

    Attributes:
        frame: 긴 형식 표(FRAME_COLUMNS). 값마다 출처·기간·공시일·연결 구분을 담는다.
        missing: 찾지 못한 항목(``field@period``).
        warnings: 대체·중복 등 주의 사항.
    """

    corp_code: str
    fiscal_year: int
    consolidation: Consolidation
    rcept_no: str
    filed_at: str
    period_end: str
    frame: pd.DataFrame
    missing: tuple[str, ...] = ()
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def value(self, name: str, period: Period = "current") -> float | None:
        """표준 항목 값(원). 없으면 None."""
        hit = self.frame.loc[(self.frame["field"] == name) & (self.frame["period"] == period), "value"]
        if hit.empty or pd.isna(hit.iloc[0]):
            return None
        return float(hit.iloc[0])

    def row(self, name: str, period: Period = "current") -> Mapping[str, Any] | None:
        """표준 항목의 출처 정보를 포함한 행."""
        hit = self.frame.loc[(self.frame["field"] == name) & (self.frame["period"] == period)]
        return None if hit.empty else hit.iloc[0].to_dict()


def parse_amount(text: Any) -> float | None:
    """DART 금액 문자열 → float. 빈 값·"-"는 None. 쉼표와 괄호 음수를 처리한다."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return None if (isinstance(text, float) and math.isnan(text)) else float(text)
    s = str(text).strip().replace(",", "")
    if s in ("", "-"):
        return None
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1]
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def filed_at_from_rcept_no(rcept_no: str) -> str:
    """접수번호(예: 20250416000526) → 접수일 ``YYYY-MM-DD``.

    Raises:
        ValueError: 앞 8자리가 날짜가 아닐 때.
    """
    s = str(rcept_no)
    if len(s) < 8 or not s[:8].isdigit():
        raise ValueError(f"접수번호 형식 오류: {rcept_no!r}")
    y, m, d = int(s[:4]), int(s[4:6]), int(s[6:8])
    calendar.monthrange(y, m)  # 월 범위 검증
    if not 1 <= d <= calendar.monthrange(y, m)[1]:
        raise ValueError(f"접수번호 날짜 오류: {rcept_no!r}")
    return f"{y:04d}-{m:02d}-{d:02d}"


def fiscal_period_end(fiscal_year: int, acc_mt: str | int = 12) -> str:
    """사업연도와 결산월 → 기말일(``YYYY-MM-DD``)."""
    m = int(acc_mt)
    return f"{fiscal_year:04d}-{m:02d}-{calendar.monthrange(fiscal_year, m)[1]:02d}"


def fetch_annual(
    client: DartClient,
    corp_code: str,
    fiscal_year: int,
    *,
    prefer: Literal["CFS", "OFS"] = "CFS",
    reprt_code: str = ANNUAL_REPORT,
) -> RawStatement | None:
    """사업보고서 전체 재무제표를 받는다. 연결 우선, 없으면 별도로 대체.

    Returns:
        RawStatement. 연결·별도 모두 없으면 None.

    Raises:
        DartApiError 계열: client.get_json 참조.
        ValueError: 응답 안에서 접수번호가 둘 이상일 때.
    """
    order = ["CFS", "OFS"] if prefer == "CFS" else ["OFS"]
    reason = None
    for fs_div in order:
        body = client.get_json(
            "fnlttSinglAcntAll",
            {"corp_code": corp_code, "bsns_year": str(fiscal_year), "reprt_code": reprt_code, "fs_div": fs_div},
        )
        if body is None or not body.get("list"):
            reason = "연결재무제표 없음(DART 013) → 별도재무제표 사용"
            continue
        rows = tuple(body["list"])
        rcepts = {str(r.get("rcept_no", "")) for r in rows}
        if len(rcepts) != 1:
            raise ValueError(f"{corp_code} {fiscal_year} {fs_div}: 접수번호가 여러 개 {sorted(rcepts)}")
        rcept_no = rcepts.pop()
        return RawStatement(
            corp_code=corp_code,
            fiscal_year=fiscal_year,
            reprt_code=reprt_code,
            fs_div=fs_div,
            rcept_no=rcept_no,
            filed_at=filed_at_from_rcept_no(rcept_no),
            fetched_at=str(body.get("_fetched_at", "")),
            rows=rows,
            fallback_reason=reason if fs_div == "OFS" and prefer == "CFS" else None,
        )
    return None


def _candidates(rows: Sequence[Mapping[str, Any]], spec: FieldSpec) -> tuple[list[Mapping[str, Any]], str]:
    """매핑 규칙에 맞는 행(재무제표 우선순위 → 공시 순서). ID 일치가 있으면 ID 결과만 쓴다."""
    def ordered(match) -> list[Mapping[str, Any]]:
        hits = [r for r in rows if r.get("sj_div") in spec.statements and match(r)]
        return sorted(hits, key=lambda r: (spec.statements.index(r["sj_div"]), int(r.get("ord") or 0)))

    by_id = ordered(lambda r: r.get("account_id") in spec.ids)
    if by_id:
        return by_id, "id"
    return ordered(lambda r: normalize_name(r.get("account_nm", "")) in spec.names), "name"


def normalize(raw: RawStatement, account_map: AccountMap, acc_mt: str | int = 12) -> NormalizedStatement:
    """원응답을 표준 항목 긴 형식 표로 바꾼다.

    지배주주 귀속 항목(owner_only):
      - 별도재무제표: 귀속 구분이 없으므로 fallback(전체) 값을 쓰고 owner_basis="전체"로 표시.
      - 연결인데 귀속 행이 없고 비지배지분 행도 없으면: 전체 값을 쓰고 경고.
      - 연결인데 귀속 행이 없고 비지배지분 행이 있으면: 전체 − 비지배로 유도(matched_by="derived").
    """
    warnings: list[str] = []
    if raw.fallback_reason:
        warnings.append(raw.fallback_reason)
    if str(int(acc_mt)) != "12":
        warnings.append(f"결산월 {acc_mt}월(12월 아님): 업종 비교 시 기간 불일치")
    period_end = fiscal_period_end(raw.fiscal_year, acc_mt)
    prior_end = fiscal_period_end(raw.fiscal_year - 1, acc_mt)
    base = {
        "fiscal_year": raw.fiscal_year, "filed_at": raw.filed_at, "fetched_at": raw.fetched_at,
        "rcept_no": raw.rcept_no, "reprt_code": raw.reprt_code, "consolidation": raw.consolidation,
        "source": "dart",
    }
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    found: dict[tuple[str, str], dict[str, Any]] = {}

    nci_partner = {"net_income_owner": "net_income_nci", "equity_owner": "noncontrolling_interests"}

    # 1) 귀속 구분이 필요 없는 항목부터 찾는다(owner_only의 대체에 필요).
    specs = sorted(account_map.fields.values(), key=lambda s: s.owner_only)
    for spec in specs:
        hits, how = _candidates(raw.rows, spec)
        for period in ("current", "prior"):
            col = _AMOUNT_COL[period]
            rec: dict[str, Any] | None = None
            valued = [(h, parse_amount(h.get(col))) for h in hits]
            valued = [(h, v) for h, v in valued if v is not None]
            if valued:
                h, v = valued[0]
                distinct = {x for _, x in valued}
                if len(distinct) > 1:
                    warnings.append(
                        f"{spec.name}@{period}: 후보 {len(valued)}개 값 불일치 {sorted(distinct)[:3]} → "
                        f"{h.get('sj_div')} '{h.get('account_nm')}' 사용"
                    )
                rec = {
                    "value": v, "currency": h.get("currency") or "KRW",
                    "owner_basis": "지배주주" if spec.owner_only else "전체",
                    "account_id": h.get("account_id"), "account_nm": h.get("account_nm"),
                    "sj_div": h.get("sj_div"), "matched_by": how,
                }
            elif spec.owner_only and spec.fallback:
                total = found.get((spec.fallback, period))
                partner = nci_partner.get(spec.name)
                nci = found.get((partner, period)) if partner else None
                if total is not None and raw.consolidation == "별도":
                    rec = {**total, "owner_basis": "전체", "matched_by": f"fallback:{spec.fallback}"}
                    if period == "current":
                        warnings.append(f"{spec.name}: 별도재무제표라 지배주주 구분 없음 → {spec.fallback} 사용")
                elif total is not None and nci is not None:
                    rec = {
                        **total, "value": total["value"] - nci["value"], "owner_basis": "지배주주",
                        "account_id": None, "account_nm": f"{spec.fallback} − {partner}", "matched_by": "derived",
                    }
                    if period == "current":
                        warnings.append(f"{spec.name}: 귀속 행 없음 → {spec.fallback} − {partner}로 유도")
                elif total is not None:
                    rec = {**total, "owner_basis": "전체", "matched_by": f"fallback:{spec.fallback}"}
                    if period == "current":
                        warnings.append(f"{spec.name}: 연결이나 귀속·비지배 행 없음 → {spec.fallback} 전체 값 사용")
            if rec is None:
                missing.append(f"{spec.name}@{period}")
                continue
            rec = {
                **base, **rec, "field": spec.name, "period": period,
                "period_end": period_end if period == "current" else prior_end,
            }
            found[(spec.name, period)] = rec
            records.append(rec)

    frame = pd.DataFrame(records, columns=FRAME_COLUMNS)
    order = {name: i for i, name in enumerate(account_map.fields)}
    frame = frame.sort_values(["period", "field"], key=lambda s: s.map(order) if s.name == "field" else s)
    return NormalizedStatement(
        corp_code=raw.corp_code,
        fiscal_year=raw.fiscal_year,
        consolidation=raw.consolidation,
        rcept_no=raw.rcept_no,
        filed_at=raw.filed_at,
        period_end=period_end,
        frame=frame.reset_index(drop=True),
        missing=tuple(missing),
        warnings=tuple(warnings),
    )
