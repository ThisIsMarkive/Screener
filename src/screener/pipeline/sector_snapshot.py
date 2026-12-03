"""업종 스냅샷: DART 재무 + 주식 수 + 종가 → ROE·PBR·PER 표와 검증 결과.

정의(비율은 소수):
- ROE = 지배주주 순이익 ÷ 평균 지배주주 자본(기초·기말). 기초가 없으면 기말만 쓰고 표시.
- 시가총액 = 보통주 종가 × (보통주 발행 − 자기주식) + Σ 우선주 종가 × (우선주 발행 − 자기주식)
- PBR = 시가총액 ÷ 기말 지배주주 자본
- PER = 시가총액 ÷ 지배주주 순이익(순이익 ≤ 0이면 NaN)

자기자본비용 r = 무위험금리 + 베타 × 주식위험프리미엄. 스크리닝 단계는 베타 1(업종 공통).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from screener.data.account_map import AccountMap, load_account_map
from screener.data.dart.client import DartClient
from screener.data.dart.corp import company_info
from screener.data.dart.financials import fetch_annual, normalize
from screener.data.dart.shares import ShareCount, latest_share_count
from screener.data.prices.fdr import PricePoint, fetch_close
from screener.screening.classify import ScreeningConfig, ScreeningResult, classify
from screener.screening.universe import GROUP_UNCLASSIFIED, Universe
from screener.validation import Check

PriceFn = Callable[[str, date], PricePoint]
SCREENING_BETA = 1.0
STALE_MONTHS = 15
PRICE_LAG_DAYS = 7
EQUITY_JUMP = 0.5
"""기초 대비 기말 지배주주 자본 변화율이 이 값을 넘으면 경고(증자·합병 등으로 평균 자본 ROE가 왜곡될 수 있음)."""
IDENTITY_TOL = 1e-4
"""대차·지배+비지배 항등식 상대 허용오차(0.01%). DART 금액은 원 단위 정수라 보통 정확히 맞는다."""


@dataclass(frozen=True)
class Assumption:
    """수기 입력 가정 하나.

    Attributes:
        value: 값(소수).
        source: "user"(수기) 또는 "auto".
        source_name: 출처(예: "금융투자협회 국고채 10년 최종호가수익률").
        as_of: 값의 기준일.
        provisional: 확정 전 임시값이면 True(출력에 "임시값" 표시).
    """

    value: float
    source_name: str
    as_of: str
    source: str = "user"
    provisional: bool = False

    def label(self) -> str:
        """출력용 표기: 값[출처, 기준일](임시값)."""
        tag = " · 임시값" if self.provisional else ""
        return f"{self.value * 100:.3g}%[{self.source_name}, {self.as_of}{tag}]"

    def gap_days(self, reference: date) -> int:
        """기준일(reference)과 값의 기준일 차이(일). 양수면 값이 더 오래됨."""
        return (reference - date.fromisoformat(self.as_of)).days


@dataclass(frozen=True)
class CostOfEquity:
    """스크리닝 자기자본비용 r = rf + β × ERP (β: config/screening.yaml의 beta)."""

    risk_free: Assumption
    equity_risk_premium: Assumption
    beta: float = SCREENING_BETA

    @property
    def r(self) -> float:
        """자기자본비용(소수)."""
        return self.risk_free.value + self.beta * self.equity_risk_premium.value

    def as_dict(self) -> dict[str, Any]:
        """출력용 사전."""
        return {
            "r": self.r,
            "formula": "r = rf + beta × ERP",
            "beta": self.beta,
            "beta_note": f"스크리닝 단계 업종 공통 베타 {self.beta:g}",
            "risk_free": asdict(self.risk_free),
            "equity_risk_premium": asdict(self.equity_risk_premium),
        }


@dataclass
class SectorSnapshot:
    """업종 스냅샷.

    Attributes:
        table: 종목별 지표와 출처 열.
        financials: 종목별 정규화 재무(긴 형식, 출처 포함).
        checks: 검증 결과.
        meta: 기준일·기준 기간·호출 수 등.
    """

    table: pd.DataFrame
    financials: pd.DataFrame
    checks: list[Check] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def _months_between(earlier: date, later: date) -> int:
    return (later.year - earlier.year) * 12 + (later.month - earlier.month)


def _rel_close(a: float, b: float, tol: float = IDENTITY_TOL) -> bool:
    return math.isclose(a, b, rel_tol=tol, abs_tol=1.0)


def compute_metrics(
    net_income_owner: float | None,
    equity_begin: float | None,
    equity_end: float | None,
    market_cap: float | None,
) -> dict[str, Any]:
    """ROE·PBR·PER과 계산 메모.

    Returns:
        roe, pbr, per, roe_basis("평균"/"기말"), notes(list).
    """
    notes: list[str] = []
    roe = pbr = per = math.nan
    basis = ""
    if net_income_owner is not None and equity_end is not None:
        if equity_begin is not None and equity_begin > 0 and equity_end > 0:
            roe, basis = net_income_owner / ((equity_begin + equity_end) / 2), "평균"
        elif equity_end > 0:
            roe, basis = net_income_owner / equity_end, "기말"
            notes.append("기초 자본 없음 → 기말 자본으로 ROE 계산")
        else:
            notes.append("지배주주 자본 ≤ 0(자본잠식): ROE·PBR 계산 안 함")
    if (
        equity_begin is not None and equity_end is not None and equity_begin > 0
        and abs(equity_end / equity_begin - 1) > EQUITY_JUMP
    ):
        notes.append(
            f"지배주주 자본 {equity_end / equity_begin - 1:+.0%} 변화(증자·합병 등 확인): 평균 자본 ROE 왜곡 가능"
        )
    if market_cap is not None and equity_end is not None and equity_end > 0:
        pbr = market_cap / equity_end
    if market_cap is not None and net_income_owner is not None:
        if net_income_owner > 0:
            per = market_cap / net_income_owner
        else:
            notes.append("지배주주 순이익 ≤ 0: PER 계산 안 함")
    return {"roe": roe, "pbr": pbr, "per": per, "roe_basis": basis, "notes": notes}


def market_cap_from(
    shares: ShareCount,
    common: PricePoint,
    preferred: Sequence[PricePoint],
) -> tuple[float, list[str]]:
    """시가총액과 메모. 우선주가 있는데 우선주 시세가 없으면 보통주만 반영하고 경고."""
    notes: list[str] = []
    cap = common.close * shares.common_outstanding
    if shares.preferred_outstanding > 0:
        if len(preferred) == 1:
            cap += preferred[0].close * shares.preferred_outstanding
        elif not preferred:
            notes.append(f"종류주 {shares.preferred_outstanding:,.0f}주 시세 미지정 → 시가총액에서 빠짐")
        else:
            notes.append("우선주 종목이 둘 이상: 종류별 주식 수 구분이 없어 첫 종목 가격으로 합산")
            cap += preferred[0].close * shares.preferred_outstanding
    elif preferred:
        notes.append("우선주 종목을 지정했으나 DART 종류주 수가 0 → 반영 안 함")
    return cap, notes


def build_snapshot(
    universe: Universe,
    fiscal_year: int,
    as_of: date,
    client: DartClient,
    *,
    account_map: AccountMap | None = None,
    price_fn: PriceFn = fetch_close,
    manual_prices: Mapping[str, PricePoint] | None = None,
    progress: Callable[[str], None] | None = None,
) -> SectorSnapshot:
    """대상 종목의 재무·주식 수·종가를 모아 스냅샷을 만든다.

    Args:
        universe: 대상 목록.
        fiscal_year: 재무 기준 사업연도(사업보고서).
        as_of: 주가·주식 수 기준일.
        client: DART 클라이언트.
        account_map: 계정 매핑. None이면 기본 파일.
        price_fn: (종목코드, 기준일) → PricePoint.
        manual_prices: 종목코드 → 수기 종가(있으면 price_fn보다 우선).
        progress: 진행 메시지 콜백.
    """
    amap = account_map or load_account_map()
    manual = dict(manual_prices or {})
    rows: list[dict[str, Any]] = []
    fin_frames: list[pd.DataFrame] = []
    checks: list[Check] = []

    def price(ticker: str) -> PricePoint:
        return manual[ticker] if ticker in manual else price_fn(ticker, as_of)

    for m in universe.members:
        if progress:
            progress(f"{m.name}({m.ticker})")
        issues: list[str] = []
        row: dict[str, Any] = {
            "ticker": m.ticker, "name": m.name, "group": m.group, "sector": universe.label,
            "universe_flags": "; ".join(m.flags), "cosmetics_share": m.cosmetics_share,
            "corp_code": m.corp_code, "fiscal_year": fiscal_year,
        }
        info = company_info(client, m.corp_code)
        acc_mt = info.acc_mt if info and info.acc_mt else "12"
        raw = fetch_annual(client, m.corp_code, fiscal_year)
        ni = eq_b = eq_e = None
        if raw is None:
            issues.append(f"FY{fiscal_year} 사업보고서 재무제표 없음")
        else:
            ns = normalize(raw, amap, acc_mt=acc_mt)
            fin_frames.append(ns.frame.assign(ticker=m.ticker, name=m.name))
            issues.extend(ns.warnings)
            ni = ns.value("net_income_owner")
            eq_e, eq_b = ns.value("equity_owner"), ns.value("equity_owner", "prior")
            owner_row = ns.row("net_income_owner") or {}
            row.update(
                period_end=ns.period_end, consolidation=ns.consolidation,
                owner_basis=owner_row.get("owner_basis", ""), filed_at=ns.filed_at, rcept_no=ns.rcept_no,
                revenue=ns.value("revenue"), operating_income=ns.value("operating_income"),
                net_income=ns.value("net_income"),
            )
            req_missing = [x for x in ns.missing if x.split("@")[0] in amap.required and x.endswith("@current")]
            if req_missing:
                issues.append(f"필수 항목 누락: {req_missing}")
            # 항등식 점검
            for period in ("current", "prior"):
                a, l, e = (ns.value(k, period) for k in ("total_assets", "total_liabilities", "equity_total"))
                if None not in (a, l, e) and not _rel_close(a, l + e):
                    issues.append(f"대차 불일치({period}): 자산 {a:,.0f} ≠ 부채+자본 {l + e:,.0f}")
                eo, nci = ns.value("equity_owner", period), ns.value("noncontrolling_interests", period)
                if ns.consolidation == "연결" and None not in (eo, nci, e) and not _rel_close(eo + nci, e):
                    issues.append(f"지배+비지배 ≠ 자본총계({period})")
            cur = set(ns.frame["currency"].dropna())
            if cur - {"KRW"}:
                issues.append(f"통화 KRW 아님: {sorted(cur)}")
            if _months_between(date.fromisoformat(ns.period_end), as_of) > STALE_MONTHS:
                issues.append(f"재무 기준일 {ns.period_end}이 기준일보다 {STALE_MONTHS}개월 넘게 앞섬")
        row.update(net_income_owner=ni, equity_owner_begin=eq_b, equity_owner_end=eq_e)

        cap = None
        shares = latest_share_count(client, m.corp_code, as_of)
        if shares is None:
            issues.append("주식 수 없음(정기보고서 주식총수 현황)")
        else:
            row.update(
                shares_common=shares.common_outstanding, shares_preferred=shares.preferred_outstanding,
                shares_as_of=shares.as_of, shares_report=shares.report, shares_rcept_no=shares.rcept_no,
                shares_skipped="; ".join(shares.skipped),
            )
            try:
                cp = price(m.ticker)
                pps = [price(p) for p in m.preferred_tickers]
            except LookupError as exc:
                issues.append(f"종가 없음: {exc}")
            else:
                cap, notes = market_cap_from(shares, cp, pps)
                issues.extend(notes)
                lag = (as_of - date.fromisoformat(cp.trade_date)).days
                if lag > PRICE_LAG_DAYS:
                    issues.append(f"종가일 {cp.trade_date}이 기준일보다 {lag}일 앞섬(거래정지 여부 확인)")
                row.update(
                    price=cp.close, price_date=cp.trade_date, price_source=cp.source,
                    preferred_prices=";".join(f"{p.ticker}:{p.close:.0f}" for p in pps),
                )
        row["market_cap"] = cap
        met = compute_metrics(ni, eq_b, eq_e, cap)
        issues.extend(met.pop("notes"))
        row.update(met)
        missing = [k for k in ("roe", "pbr") if not isinstance(row[k], float) or math.isnan(row[k])]
        row["not_computable"] = f"지표 계산 불가({', '.join(missing)}): " + "; ".join(issues) if missing else ""
        row["issues"] = " | ".join(issues)
        rows.append(row)

    table = pd.DataFrame(rows)
    for _, r in table.iterrows():
        status = "실패" if r["not_computable"] else ("경고" if r["issues"] else "통과")
        checks.append(Check("수집", f"{r['name']}({r['ticker']})", status, r["issues"] or "재무·주식 수·종가 정상"))
    financials = pd.concat(fin_frames, ignore_index=True) if fin_frames else pd.DataFrame()
    meta = {
        "universe": universe.key, "sector": universe.label, "universe_rule": universe.rule,
        "fiscal_year": fiscal_year, "basis_period": f"FY{fiscal_year} 연간(사업보고서, 연결 우선)",
        "as_of": as_of.isoformat(), "n_members": len(universe.members),
        "dart_network_calls": client.network_calls, "dart_cache_hits": client.cache_hits,
    }
    return SectorSnapshot(table=table, financials=financials, checks=checks, meta=meta)


def group_medians(
    table: pd.DataFrame,
    group_col: str = "group",
    skip_groups: Sequence[str] = (GROUP_UNCLASSIFIED,),
) -> pd.DataFrame:
    """그룹별·전체 중앙값(PBR·ROE·PER)과 표본 수.

    ``skip_groups``(기본: 미분류)는 그룹 행을 만들지 않지만 "전체"에는 들어간다.
    결과의 ``attrs["skipped"]``에 {그룹: 종목 수}를 남긴다.

    ROE·PBR이 있고 PBR > 0인 종목만 통계에 넣는다(classify와 같은 기준). PER은 양수만.
    판정 결과 열(verdict)이 있으면 그룹별 판정 건수도 붙인다.
    """
    def summarize(label: str, sub: pd.DataFrame) -> dict[str, Any]:
        valid = sub[sub["roe"].notna() & sub["pbr"].notna() & (sub["pbr"] > 0)]
        per = valid["per"][valid["per"] > 0] if "per" in valid else pd.Series(dtype=float)
        out = {
            "group": label, "n_members": len(sub), "n_valid": len(valid),
            "median_pbr": valid["pbr"].median(), "median_roe": valid["roe"].median(),
            "median_per": per.median(), "n_per": len(per),
        }
        if "verdict" in sub:
            for v, n in sub["verdict"].value_counts().items():
                out[f"n_{v}"] = int(n)
        return out

    present = table[group_col].dropna().unique()
    rows = [summarize(g, table[table[group_col] == g]) for g in present if g not in skip_groups]
    rows.append(summarize("전체", table))
    out = pd.DataFrame(rows)
    out = out.fillna({c: 0 for c in out.columns if c.startswith("n_")})
    out.attrs["skipped"] = {g: int((table[group_col] == g).sum()) for g in present if g in skip_groups}
    return out


def run_screening(
    snapshot: SectorSnapshot,
    cost_of_equity: CostOfEquity,
    g: Assumption,
    config: ScreeningConfig | None = None,
) -> tuple[ScreeningResult, pd.DataFrame]:
    """스냅샷으로 판정(대상 전체 비교집단)하고 그룹별 중앙값을 함께 돌려준다."""
    # 지표를 못 구한 종목은 roe·pbr이 NaN이라 classify가 "결측"으로 판정 불가 처리한다.
    # 상세 사유는 스냅샷의 not_computable·issues 열에 있고 결과 표에 붙인다.
    cols = ["ticker", "name", "sector", "roe", "pbr", "per"]
    result = classify(
        snapshot.table[cols], r=cost_of_equity.r, g=g.value, config=config,
        sources={"r": "user", "g": g.source},
    )
    extra = [c for c in ("group", "universe_flags", "cosmetics_share", "not_computable", "issues")
             if c in snapshot.table.columns]
    merged = result.table.merge(snapshot.table[["ticker", *extra]], on="ticker", how="left")
    result = ScreeningResult(merged, result.peer_groups, result.r, result.g, result.config, result.sources)
    return result, group_medians(merged)


def _reason_kind(reason: object) -> str:
    """사유 문장의 종류: 숫자(r·ROE 값 등)를 지운 문장. r만 바뀌어 숫자만 달라진 사유는 같은 종류."""
    return re.sub(r"-?[0-9.]+%?", "#", str(reason))


def verdict_shift(base: ScreeningResult, other: ScreeningResult) -> pd.DataFrame:
    """두 판정 결과(예: 이번 r vs 비교 r 9%)의 판정별 건수와 판정·사유가 바뀐 종목.

    Returns:
        열 ticker, name, kind("판정"|"사유"), verdict_base, verdict_other, reason_base, reason_other.
        판정이 다르거나, 판정은 같고 사유의 종류가 다른 종목만(숫자만 다른 사유는 제외).
        attrs["counts"]: 판정별 건수(열 base, other), attrs["r_base"], attrs["r_other"].
    """
    a = base.table.set_index("ticker")
    b = other.table.set_index("ticker")
    rows = []
    for t in a.index:
        va, vb = a.at[t, "verdict"], b.at[t, "verdict"]
        ra, rb = a.at[t, "reason"], b.at[t, "reason"]
        if va != vb or _reason_kind(ra) != _reason_kind(rb):
            rows.append((t, a.at[t, "name"], "판정" if va != vb else "사유", va, vb, ra, rb))
    out = pd.DataFrame(rows, columns=["ticker", "name", "kind", "verdict_base", "verdict_other", "reason_base", "reason_other"])
    counts = pd.DataFrame({"base": a["verdict"].value_counts(), "other": b["verdict"].value_counts()}).fillna(0).astype(int)
    out.attrs["counts"] = counts
    out.attrs["r_base"], out.attrs["r_other"] = base.r, other.r
    return out
