"""기업 페이지 계산: 엔진 기능을 실데이터로 보여준다.

계산은 모두 valuation 엔진 함수로 하고, 여기서는 입력을 모으고 출처를 붙인다.
- 재무: DART 사업보고서(연결 우선) 표준 계정(``config/account_map.yaml``).
- 이자부부채·이자비용·영업 관련 금융자산: ``config/company/{ticker}.yaml``의 주석 값. 인용문을 공시 원문과 대조한다.
- 일반 규칙(비영업자산 분류, 영업자산 예외, 베타 품질 기준, DCF 기본 가정, 예측 세율): ``config/valuation.yaml``
  (``report.rules``). 이 모듈에는 회사별 값이나 규칙 상수를 두지 않는다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from screener.data.dart.documents import squash
from screener.data.dart.financials import NormalizedStatement
from screener.validation import Check
from screener.report.rules import ValuationRules, load_valuation_rules
from screener.valuation.dcf import DcfInput, DcfResult, DcfSensitivity, run_dcf
from screener.valuation.dupont import DupontChangeResult, DupontInput, DupontResult, dupont, dupont_change
from screener.valuation.multiples import SensitivityGrid, implied_roe, justified_pbr, justified_per, sensitivity_grid
from screener.valuation.roic import (
    InvestedCapitalInput,
    InvestedCapitalResult,
    NopatResult,
    RoicResult,
    invested_capital,
    nopat,
    roic,
)
from screener.valuation.wacc import BetaResult, WaccResult, pretax_cost_of_debt, wacc

COMPANY_DIR = Path(__file__).resolve().parents[3] / "config" / "company"
DEBT_ITEMS = ("short_term_borrowings", "long_term_borrowings", "bonds", "lease_liabilities")
OTHER_DEBT_ITEMS = ("redeemable_preferred_liability",)


# --- 주석 입력 ---------------------------------------------------------------

@dataclass(frozen=True)
class NoteItem:
    """주석에서 옮긴 값 하나(원). 여러 줄을 더한 값이면 parts에 줄별 금액이 있다."""

    key: str
    label: str
    note: str
    current_parts: tuple[float, ...]
    prior_parts: tuple[float, ...]
    quote: str
    operating_exception: tuple[str, str] | None = None
    """(규칙 키, 재무상태표 계정): 이 금액을 그 계정에서 빼서 영업자산으로 남긴다(config/valuation.yaml)."""
    absent_zero: str | None = None
    """0원이 원문에 "-"로 적히지 않고 해당 칸 자체가 없을 때 그 사유. 이때 0원은 인용문 대조에서 빼고 사유를 남긴다."""

    @property
    def current(self) -> float:
        return float(sum(self.current_parts))

    @property
    def prior(self) -> float:
        return float(sum(self.prior_parts))


@dataclass(frozen=True)
class CompanyNotes:
    """기업 입력 파일(``config/company/{ticker}.yaml``)."""

    ticker: str
    name: str
    fiscal_year: int
    rcept_no: str
    document_part: str
    document_label: str
    items: Mapping[str, NoteItem]
    path: str

    def value(self, key: str, period: str = "current") -> float | None:
        it = self.items.get(key)
        return None if it is None else (it.current if period == "current" else it.prior)

    def source(self, key: str) -> str:
        it = self.items[key]
        return f"{self.document_label}(접수 {self.rcept_no}) {it.note}"


def _parts(v: Any) -> tuple[float, ...]:
    return tuple(float(x) for x in v) if isinstance(v, list) else (float(v),)


def load_company_notes(ticker: str, base_dir: str | Path = COMPANY_DIR) -> CompanyNotes:
    """기업 입력 파일을 읽는다.

    Raises:
        FileNotFoundError: 파일이 없을 때.
        ValueError: 종목코드 불일치, 음수 금액.
    """
    path = Path(base_dir) / f"{ticker}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if str(raw.get("ticker")) != ticker:
        raise ValueError(f"{path.name}: ticker {raw.get('ticker')} ≠ {ticker}")
    items: dict[str, NoteItem] = {}
    for key, v in (raw.get("items") or {}).items():
        oe = v.get("operating_exception")
        it = NoteItem(key, str(v["label"]), str(v["note"]), _parts(v["current"]), _parts(v["prior"]), str(v["quote"]),
                      (str(oe["rule"]), str(oe["account"])) if oe else None,
                      str(v["absent_zero"]) if v.get("absent_zero") else None)
        if min(it.current_parts + it.prior_parts) < 0:
            raise ValueError(f"{path.name}: {key} 금액은 0 이상이어야 함")
        items[key] = it
    return CompanyNotes(
        ticker=ticker, name=str(raw["name"]), fiscal_year=int(raw["fiscal_year"]), rcept_no=str(raw["rcept_no"]),
        document_part=str(raw["document_part"]), document_label=str(raw["document_label"]), items=items,
        path=str(path),
    )


def _fmt_amount(v: float) -> str:
    return f"{v:,.0f}" if v else "-"


def verify_notes(notes: CompanyNotes, document_text: str | None) -> list[Check]:
    """주석 값의 인용문이 원문에 있는지, 인용문 안에 금액이 그대로 있는지 대조한다.

    0원은 원문에서 "-"로 표기되므로 금액 확인을 "-"로 한다.
    """
    out: list[Check] = []
    if document_text is None:
        return [Check("기업 입력", f"주석 원문 대조 {notes.name}", "실패",
                      f"원문({notes.document_part})을 읽지 못함")]
    text = squash(document_text)
    for it in notes.items.values():
        name = f"주석 {it.label}"
        if squash(it.quote) not in text:
            out.append(Check("기업 입력", name, "실패", f"인용문이 원문에 없음: {it.quote[:40]}…"))
            continue
        q = squash(it.quote)
        amounts = [v for v in it.current_parts + it.prior_parts if v or it.absent_zero is None]
        absent = [_fmt_amount(v) for v in amounts if squash(_fmt_amount(v)) not in q]
        if absent:
            out.append(Check("기업 입력", name, "실패", f"인용문에 금액이 없음: {absent}"))
        else:
            tail = f" (0원: {it.absent_zero})" if it.absent_zero else ""
            out.append(Check("기업 입력", name, "통과",
                             f"{it.note}: 당기말 {it.current:,.0f} / 전기말 {it.prior:,.0f}원, 원문 일치{tail}"))
    return out


# --- 분석 결과 ---------------------------------------------------------------

@dataclass(frozen=True)
class CostInputs:
    """할인율 입력(스크리닝 assumptions.yaml에서 읽은 값과 출처)."""

    risk_free: float
    risk_free_source: str
    erp: float
    erp_source: str
    g: float
    g_source: str
    screening_r: float
    screening_beta: float = 1.0


@dataclass(frozen=True)
class CompanyAnalysis:
    """기업 페이지 데이터. 모든 수치는 provenance의 같은 키에 출처·기준일이 있다."""

    ticker: str
    name: str
    group: str
    fiscal_year: int
    price: float
    price_date: str
    market_cap: float
    shares: float
    roe: float
    pbr: float
    per: float | None
    justified_pbr: float
    justified_per: float
    implied_roe: float
    implied_grid: SensitivityGrid
    five_year: pd.DataFrame
    dupont_years: Mapping[int, DupontResult]
    dupont_change: DupontChangeResult
    nopat: NopatResult
    ic_begin: InvestedCapitalResult
    ic_end: InvestedCapitalResult
    roic: RoicResult
    beta: BetaResult
    beta_used: float
    beta_note: str
    cost_of_debt_pretax: float | None
    total_debt: float
    net_debt: float
    wacc: WaccResult
    dcf: DcfResult
    dcf_sensitivity: DcfSensitivity
    costs: CostInputs
    provenance: Mapping[str, str]
    checks: tuple[Check, ...] = field(default_factory=tuple)
    rules: ValuationRules | None = None
    item_labels: Mapping[str, str] = field(default_factory=dict)
    """투하자본 표 자산 항목 이름: 규칙 파일의 자산 이름(예외 대상이면 '영업 관련 제외') + 회사 입력의 예외 이름."""

    @property
    def headline(self) -> str:
        """결론 문장. 정당 배수와 시장 가정 장기 ROE."""
        return (f"{self.name}: PBR {self.pbr:.2f}배, 정당 PBR {self.justified_pbr:.2f}배. "
                f"시장은 장기 ROE {self.implied_roe * 100:.1f}%를 가정한다")


def _v(ns: NormalizedStatement, key: str, period: str = "current") -> float | None:
    return ns.value(key, period)


def _need(ns: NormalizedStatement, key: str, period: str = "current") -> float:
    v = ns.value(key, period)
    if v is None:
        raise ValueError(f"FY{ns.fiscal_year} {key}@{period} 없음")
    return v


def five_year_table(statements: Mapping[int, NormalizedStatement]) -> pd.DataFrame:
    """연도별 매출·영업이익·지배주주 순이익·지배주주 자본·ROE(평균 자본)와 공시 정보."""
    rows = []
    for fy in sorted(statements):
        ns = statements[fy]
        ni, eq, eq0 = _v(ns, "net_income_owner"), _v(ns, "equity_owner"), _v(ns, "equity_owner", "prior")
        avg = (eq + eq0) / 2 if None not in (eq, eq0) else None
        rows.append({
            "year": fy, "revenue": _v(ns, "revenue"), "operating_income": _v(ns, "operating_income"),
            "net_income_owner": ni, "equity_owner": eq,
            "roe": ni / avg if ni is not None and avg else math.nan,
            "operating_margin": (_v(ns, "operating_income") or math.nan) / (_v(ns, "revenue") or math.nan),
            "consolidation": ns.consolidation, "rcept_no": ns.rcept_no, "filed_at": ns.filed_at,
        })
    return pd.DataFrame(rows)


def _dupont(ns: NormalizedStatement) -> DupontResult:
    return dupont(DupontInput(
        net_income=_need(ns, "net_income_owner"), revenue=_need(ns, "revenue"),
        assets_end=_need(ns, "total_assets"), equity_end=_need(ns, "equity_owner"),
        assets_begin=_v(ns, "total_assets", "prior"), equity_begin=_v(ns, "equity_owner", "prior"),
        nci_end=_v(ns, "noncontrolling_interests"), nci_begin=_v(ns, "noncontrolling_interests", "prior"),
    ), sources={k: "auto" for k in ("net_income", "revenue", "assets_end", "equity_end", "assets_begin",
                                    "equity_begin", "nci_end", "nci_begin")})


def _ic(ns: NormalizedStatement, notes: CompanyNotes, period: str, rules: ValuationRules) -> InvestedCapitalResult:
    """투하자본. 자산 분류와 영업자산 예외는 규칙 파일, 예외 금액은 회사 입력 파일에서 읽는다.

    Raises:
        ValueError: 회사 입력의 예외가 규칙에 없거나 대상 계정이 아니거나, 예외 금액이 계정 금액보다 클 때.
    """
    operating: dict[str, float] = {}
    deduct: dict[str, float] = {}
    for it in notes.items.values():
        if it.operating_exception is None:
            continue
        rule_key, account = it.operating_exception
        rule = rules.operating_exceptions.get(rule_key)
        if rule is None or account not in rule.applies_to:
            raise ValueError(f"{notes.path}: {it.key}의 operating_exception({rule_key}, {account})이 "
                             f"규칙({rules.path})에 없음")
        amount = it.current if period == "current" else it.prior
        if amount:
            operating[it.key] = amount
            deduct[account] = deduct.get(account, 0.0) + amount
    assets: dict[str, float | None] = {}
    for a in rules.assets.values():
        total = _v(ns, a.account, period)
        d = deduct.get(a.account, 0.0)
        if d and (total is None or d > total):
            raise ValueError(f"영업자산 예외 {d:,.0f}원이 재무상태표 {a.label}({total})보다 큼")
        assets[a.field] = None if total is None else total - d
    x = InvestedCapitalInput(
        total_equity=_v(ns, "equity_total", period),
        short_term_borrowings=notes.value("short_term_borrowings", period),
        long_term_borrowings=notes.value("long_term_borrowings", period),
        bonds=notes.value("bonds", period),
        lease_liabilities=notes.value("lease_liabilities", period),
        **assets,
        other_assets=operating,
        other_debt={k: notes.value(k, period) for k in OTHER_DEBT_ITEMS if notes.value(k, period) is not None},
    )
    src = {"total_equity": "auto", **{f: "auto" for f in assets}}
    src.update({k: "user" for k in DEBT_ITEMS})
    src.update({k: "user" for k in (*x.other_debt, *operating)})
    cls = {**rules.classification(), **{k: "operating" for k in operating}}
    return invested_capital(x, sources=src, classification=cls)


def _item_labels(rules: ValuationRules, notes: CompanyNotes) -> dict[str, str]:
    excepted = {it.operating_exception[1] for it in notes.items.values() if it.operating_exception}
    out = {a.field: a.label + ("(영업 관련 제외)" if a.account in excepted else "") for a in rules.assets.values()}
    out.update({it.key: it.label.split("(")[0] for it in notes.items.values() if it.operating_exception})
    return out


def ronic_equals_wacc_sensitivity(
    x: DcfInput, wacc_values: Sequence[float], g_values: Sequence[float]
) -> DcfSensitivity:
    """주당가치 WACC × 잔존 g 민감도. 기본 가정(RONIC = WACC)을 칸마다 유지한다.

    엔진의 dcf_sensitivity는 RONIC을 입력값으로 고정하므로, WACC를 바꾸면 RONIC ≠ WACC가 되어
    기본 가정과 어긋난다. 여기서는 칸마다 RONIC도 그 칸의 WACC로 둔다(매출성장률 입력은 그대로).
    """
    from dataclasses import replace

    import numpy as np

    vals = np.full((len(wacc_values), len(g_values)), np.nan)
    reasons: list[list[str | None]] = [[None] * len(g_values) for _ in wacc_values]
    for i, w_ in enumerate(wacc_values):
        for j, g_ in enumerate(g_values):
            if g_ >= w_:
                reasons[i][j] = "g ≥ WACC: 잔존가치 해가 없음"
                continue
            v = run_dcf(replace(x, wacc=w_, terminal_wacc=None, ronic=w_, terminal_growth=g_)).per_share
            vals[i, j] = np.nan if v is None else v
    idx, cols = pd.Index(list(wacc_values), name="wacc"), pd.Index(list(g_values), name="g")
    return DcfSensitivity(pd.DataFrame(vals, index=idx, columns=cols),
                          pd.DataFrame(np.array(reasons, dtype=object), index=idx, columns=cols, dtype=object),
                          "per_share")


def _grid(center: float, step: float, n: int = 2) -> list[float]:
    return [round(center + step * i, 6) for i in range(-n, n + 1)]


def build_company_analysis(
    *,
    statements: Mapping[int, NormalizedStatement],
    snapshot_row: Mapping[str, Any],
    notes: CompanyNotes,
    notes_checks: Sequence[Check],
    beta: BetaResult,
    beta_source: str,
    costs: CostInputs,
    rules: ValuationRules | None = None,
) -> CompanyAnalysis:
    """기업 페이지 계산. 입력은 모두 미리 모아 넘긴다(네트워크 없음, 테스트 가능).

    Args:
        statements: 사업연도 → 정규화 재무제표. 마지막 연도가 기준연도(notes.fiscal_year)여야 한다.
        snapshot_row: 스크리닝 스냅샷의 이 종목 행(종가·시가총액·주식 수·ROE·PBR).
        notes: 주석 입력. notes_checks: verify_notes 결과.
        beta: 개별 베타. beta_source: 베타 출처 문구.
        costs: 무위험금리·ERP·g와 스크리닝 r·베타.
        rules: 일반 규칙. None이면 ``config/valuation.yaml``.

    Raises:
        ValueError: 기준연도 재무제표가 없거나 필수 계정이 없을 때.
    """
    rules = rules or load_valuation_rules()
    br, dr, tax = rules.beta, rules.dcf, rules.forecast_tax_rate
    fy = notes.fiscal_year
    if fy not in statements or fy - 1 not in statements:
        raise ValueError(f"FY{fy}·FY{fy - 1} 재무제표가 모두 필요함: {sorted(statements)}")
    ns, ns0 = statements[fy], statements[fy - 1]
    r, g = costs.screening_r, costs.g
    row = dict(snapshot_row)
    roe, pbr = float(row["roe"]), float(row["pbr"])
    per = float(row["per"]) if row.get("per") not in (None, "") and not pd.isna(row.get("per")) else None
    cap, price = float(row["market_cap"]), float(row["price"])
    shares = float(row["shares_common"]) + float(row.get("shares_preferred") or 0)

    jp = justified_pbr(roe, r, g)
    jpe = justified_per(roe, r, g)
    impl = implied_roe(pbr, r, g, sources={"pbr": "auto"})
    igrid = sensitivity_grid(implied_roe, _grid(r, dr.sensitivity_step), list(dr.sensitivity_g), pbr=pbr)

    dp = {fy - 1: _dupont(ns0), fy: _dupont(ns)}
    dch = dupont_change(dp[fy - 1], dp[fy])

    nop = nopat(_need(ns, "operating_income"), income_tax=_v(ns, "income_tax"),
                pretax_income=_v(ns, "pretax_income"), fiscal_year=fy,
                sources={"operating_income": "auto", "income_tax": "auto", "pretax_income": "auto"})
    ic0, ic1 = _ic(ns, notes, "prior", rules), _ic(ns, notes, "current", rules)
    rc = roic(nop, ic1, ic0)

    debt_end = sum(ic1.debt.values())
    debt_begin = sum(ic0.debt.values())
    net_fields = {rules.assets[a].field for a in rules.wacc_net_debt_deducts}
    cash_like = sum(v for k, v in ic1.nonoperating.items() if k in net_fields)
    net_debt = debt_end - cash_like
    t_stat = beta.beta / beta.stderr if beta.stderr > 0 else math.inf
    beta_ok = br.passes(beta.r_squared, t_stat)
    beta_used = beta.beta if beta_ok else br.fallback
    beta_note = (f"회귀 베타 {beta.beta:.2f} 사용(R² {beta.r_squared:.2f}, t {t_stat:.1f})" if beta_ok else
                 f"회귀 베타 {beta.beta:.2f}는 R² {beta.r_squared:.2f}, t {t_stat:.1f}로 기준({br.describe()}) "
                 f"미달 → {br.fallback_label} {br.fallback:g} 사용")
    interest = notes.value("interest_expense")
    kd = pretax_cost_of_debt(interest, debt_begin, debt_end) if interest is not None else None
    w = wacc(risk_free=costs.risk_free, beta=beta_used, mrp=costs.erp, market_cap=cap, net_debt=net_debt,
             tax_rate=tax, pretax_cost_of_debt=kd,
             sources={"risk_free": "user", "beta": "derived" if beta_ok else "user", "mrp": "user", "market_cap": "auto",
                      "net_debt": "derived", "tax_rate": "user", "pretax_cost_of_debt": "derived"})

    rev = _need(ns, "revenue")
    margin = _need(ns, "operating_income") / rev
    if ic1.value is None or ic1.value <= 0:
        raise ValueError("기준연도 투하자본 ≤ 0: 투하자본회전율 기본 가정을 쓸 수 없음")
    turnover = rev / ic1.value
    nci = _v(ns, "noncontrolling_interests") or 0.0
    n = dr.horizon_years
    dcf_in = DcfInput(
        base_revenue=rev, base_invested_capital=ic1.value,
        revenue_growth=[g] * n, operating_margin=[margin] * n,
        reinvestment=[turnover] * n, wacc=w.value, terminal_growth=g, ronic=w.value, tax_rate=tax,
        reinvestment_mode="turnover", nonoperating_assets=sum(ic1.nonoperating.values()),
        net_debt=debt_end, minority_interest=nci, shares=shares,
        sources={"base_revenue": "auto", "base_invested_capital": "derived", "revenue_growth": "user",
                 "operating_margin": "derived", "reinvestment": "derived", "wacc": "derived",
                 "terminal_growth": "user", "ronic": "user"},
    )
    res = run_dcf(dcf_in)
    sens = ronic_equals_wacc_sensitivity(dcf_in, _grid(w.value, dr.sensitivity_step), list(dr.sensitivity_g))

    dart = f"DART FY{fy} 사업보고서({ns.consolidation}, 접수 {ns.rcept_no}, 공시일 {ns.filed_at})"
    price_src = f"종가 {row['price_date']} ({row['price_source']})"
    shares_src = f"{row.get('shares_report', '')} 주식총수 현황(기준 {row.get('shares_as_of', '')})"
    r_src = (f"r {r:.2%} = 무위험금리 {costs.risk_free:.2%}[{costs.risk_free_source}] + {costs.screening_beta:g} × ERP "
             f"{costs.erp:.2%}[{costs.erp_source}]")
    g_src = f"g {g:.0%}[{costs.g_source}]"
    prov = {
        "price": price_src, "market_cap": f"{price_src} × {shares_src}",
        "roe_pbr": f"{dart}, 지배주주 순이익 ÷ 평균 지배주주 자본 / 시가총액 ÷ 기말 지배주주 자본; {price_src}",
        "justified": f"{r_src}, {g_src}, 스크리닝과 같은 베타 {costs.screening_beta:g}",
        "five_year": "DART 각 연도 사업보고서(" + ", ".join(
            f"FY{y} 접수 {statements[y].rcept_no}" for y in sorted(statements)) + ")",
        "dupont": f"{dart}·DART FY{fy - 1} 사업보고서(접수 {ns0.rcept_no})",
        "nopat": f"{dart} 영업이익 × (1 − 유효세율 {nop.tax.rate:.1%})",
        "invested_capital": (f"자본총계·{rules.nonoperating_labels()}: {dart}; 차입금·사채·리스·상환전환우선주부채"
                             + "".join(f"·{rules.operating_exceptions[r_].label}(영업자산으로 남김)"
                                       for r_ in dict.fromkeys(it.operating_exception[0] for it in notes.items.values()
                                                               if it.operating_exception))
                             + f": {notes.document_label}(접수 {notes.rcept_no}) 주석, 원문 대조; 분류 규칙 {rules.path_name}"),
        "beta": f"{beta_source}. {beta_note}",
        "wacc": (f"ke = 무위험금리 {costs.risk_free:.2%}[{costs.risk_free_source}] + 베타 {beta_used:.2f} × ERP "
                 f"{costs.erp:.2%}; 세전 타인자본비용 = 이자비용[{notes.source('interest_expense')}] ÷ 평균 이자부부채; "
                 f"세율 {tax:.1%}({rules.forecast_tax_year} 귀속 법정세율); 가중치 = 시가총액 : 순차입금"),
        "dcf": (f"{dr.disclaimer}. 기준연도 FY{fy}: 매출 {rev / 1e8:,.0f}억 원, 영업이익률 {margin:.1%}, "
                f"투하자본회전율 {turnover:.2f}회(매출 ÷ 기말 투하자본) 유지, 매출성장률 = g {g:.0%}, "
                f"RONIC = WACC, 예측 {n}년, 세율 {tax:.1%}; "
                f"주주가치 = 기업가치 + 비영업자산({rules.nonoperating_labels()}) − 이자부부채 − 비지배지분"),
        "shares": shares_src,
    }

    checks = list(notes_checks)
    checks.append(Check("기업 계산", "DCF = EP 기업가치", "통과" if math.isclose(
        res.enterprise_value, res.enterprise_value_ep, rel_tol=1e-8) else "실패",
        f"DCF {res.enterprise_value:,.0f} / EP {res.enterprise_value_ep:,.0f}원"))
    checks.append(Check("기업 계산", "투하자본 항목", "통과" if ic1.complete and ic0.complete else "경고",
                        "표준 항목 모두 입력" if ic1.complete and ic0.complete else f"누락: {rc.missing}"))
    checks.append(Check("기업 계산", "개별 베타 회귀 품질", "통과" if beta_ok and beta.n >= br.min_observations else "경고",
                        f"주간 수익률 {beta.n}개, {beta_note}"))
    checks.append(Check("기업 계산", "ROE 재계산", "통과" if math.isclose(dp[fy].roe or 0, roe, rel_tol=1e-9) else "실패",
                        f"듀퐁 ROE {dp[fy].roe:.4%} / 스크리닝 ROE {roe:.4%}"))
    for wmsg in (*w.warnings, *res.warnings, *rc.warnings):
        checks.append(Check("기업 계산", "엔진 경고", "경고", wmsg))
    checks.append(Check("기업 계산", "일회성 손익 정상화", "경고",
                        "미구현: 보고 이익을 그대로 정상 이익으로 사용"))

    return CompanyAnalysis(
        ticker=notes.ticker, name=notes.name, group=str(row.get("group", "")), fiscal_year=fy,
        price=price, price_date=str(row["price_date"]), market_cap=cap, shares=shares,
        roe=roe, pbr=pbr, per=per, justified_pbr=jp.value, justified_per=jpe.value, implied_roe=impl.value,
        implied_grid=igrid, five_year=five_year_table(statements), dupont_years=dp, dupont_change=dch,
        nopat=nop, ic_begin=ic0, ic_end=ic1, roic=rc, beta=beta, beta_used=beta_used, beta_note=beta_note,
        cost_of_debt_pretax=kd,
        total_debt=debt_end, net_debt=net_debt, wacc=w, dcf=res, dcf_sensitivity=sens, costs=costs,
        provenance=prov, checks=tuple(checks), rules=rules, item_labels=_item_labels(rules, notes),
    )


# --- 수집(네트워크·캐시) -------------------------------------------------------

def beta_window(as_of: date, years: int) -> tuple[date, date]:
    """베타 회귀 가격 기간(기준일까지 years년)."""
    return as_of - timedelta(days=365 * years + 7), as_of


@dataclass(frozen=True)
class CompanyInputs:
    """collect_company_inputs 결과(build_company_analysis의 입력)."""

    statements: Mapping[int, NormalizedStatement]
    notes: CompanyNotes
    notes_checks: tuple[Check, ...]
    beta: BetaResult
    beta_source: str


def collect_company_inputs(
    client: Any,
    corp_code: str,
    ticker: str,
    as_of: date,
    *,
    years: int = 5,
    history_fn: Any = None,
    company_dir: str | Path = COMPANY_DIR,
    rules: ValuationRules | None = None,
) -> CompanyInputs:
    """DART 재무(기준연도 포함 years개 연도)·공시 원문·주가 이력을 모은다. 캐시가 있으면 재사용한다.

    Args:
        client: DartClient.
        corp_code: DART 고유번호. ticker: 종목코드.
        as_of: 주가 기준일(베타 회귀 마지막 날).
        years: 5년 실적 표 연도 수.
        history_fn: (ticker, start, end) → PriceHistory. None이면 FinanceDataReader.
        company_dir: 기업 입력 파일 폴더.
        rules: 일반 규칙(베타 기간·빈도·기준 지수). None이면 ``config/valuation.yaml``.
    """
    from screener.data.account_map import load_account_map
    from screener.data.dart.corp import company_info
    from screener.data.dart.documents import part_text
    from screener.data.dart.financials import fetch_annual, normalize
    from screener.data.prices.fdr import fetch_history
    from screener.valuation.wacc import estimate_beta

    notes = load_company_notes(ticker, company_dir)
    amap = load_account_map()
    info = company_info(client, corp_code)
    acc_mt = info.acc_mt if info and info.acc_mt else "12"
    statements: dict[int, NormalizedStatement] = {}
    for fy in range(notes.fiscal_year - years + 1, notes.fiscal_year + 1):
        raw = fetch_annual(client, corp_code, fy)
        if raw is not None:
            statements[fy] = normalize(raw, amap, acc_mt=acc_mt)
    if statements[notes.fiscal_year].rcept_no != notes.rcept_no:
        raise ValueError(f"기업 입력 파일 접수번호 {notes.rcept_no} ≠ DART 재무 {statements[notes.fiscal_year].rcept_no}")
    try:
        text = part_text(client.get_document_zip(notes.rcept_no), notes.document_part)
    except KeyError:
        text = None
    br = (rules or load_valuation_rules()).beta
    hist = history_fn or fetch_history
    start, end = beta_window(as_of, br.window_years)
    stock, index = hist(ticker, start, end), hist(br.market_index, start, end)
    beta = estimate_beta(stock.closes, index.closes, freq=br.frequency)
    unit = {"W": "주간", "M": "월간"}[br.frequency]
    src = (f"{unit} 수익률 {beta.n}개({beta.start.date()}~{beta.end.date()}), {ticker}·{br.market_index}"
           f"({br.market_index_label}) 종가 FinanceDataReader({stock.source}, {index.source})")
    return CompanyInputs(statements, notes, tuple(verify_notes(notes, text)), beta, src)
