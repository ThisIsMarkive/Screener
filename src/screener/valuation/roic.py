"""ROIC와 투하자본 (맥킨지 틀).

- NOPAT = 영업이익 × (1 − 세율)
- 투하자본(조달 측) = 자본총계 + 이자부부채 − 비영업자산
- ROIC = NOPAT / 평균 투하자본 (기초·기말 평균, 기초가 없으면 기말)

금융업(은행·보험·증권)은 ROIC를 쓰지 않으므로 계산하지 않고 사유를 돌려준다.
금액 단위는 호출하는 쪽이 통일한다(원 권장).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Literal

from screener.valuation._types import Source, resolve_sources

STATUTORY_TAX_RATES: tuple[tuple[int, int | None, float], ...] = (
    (2018, 2022, 0.275),  # 법인세 최고세율 25% + 지방소득세 2.5%
    (2023, 2025, 0.264),  # 법인세 최고세율 24% + 지방소득세 2.4%
    (2026, None, 0.275),  # 법인세 최고세율 25% + 지방소득세 2.5%
)
"""사업연도(귀속)별 법정 최고세율(지방소득세 포함): (시작 연도, 끝 연도 또는 None, 세율).
2017년 이전 연도는 표에 없다(조회 시 ValueError)."""

FORECAST_TAX_RATE = 0.275
"""DCF 예측기간 기본 세율(2026 귀속부터의 법정 최고세율)."""


def statutory_tax_rate(fiscal_year: int) -> float:
    """사업연도(귀속)의 법정 최고세율(지방소득세 포함).

    Raises:
        ValueError: 세율표에 없는 연도.
    """
    for start, end, rate in STATUTORY_TAX_RATES:
        if fiscal_year >= start and (end is None or fiscal_year <= end):
            return rate
    raise ValueError(f"{fiscal_year} 귀속 법정세율이 세율표에 없음: statutory_rate로 직접 입력")

EFFECTIVE_RATE_BOUNDS = (0.0, 0.60)
"""유효세율이 이 범위를 벗어나면 법정세율로 대체한다."""

REASON_FINANCIAL = "금융업: ROIC·투하자본을 쓰지 않음(자기자본 기준 정당 PBR만 적용)"

Classification = Literal["operating", "nonoperating"]

# 자산 항목의 기본 분류. 사용자가 classification 인자로 바꿀 수 있다.
DEFAULT_ASSET_CLASSIFICATION: Mapping[str, Classification] = {
    "cash": "nonoperating",
    "short_term_investments": "nonoperating",
    "investments_in_associates": "nonoperating",
    "long_term_financial_assets": "nonoperating",
}


@dataclass(frozen=True)
class TaxRateResult:
    """NOPAT에 쓴 세율과 결정 근거."""

    rate: float
    method: Literal["input", "effective", "statutory"]
    effective_rate: float | None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class NopatResult:
    """NOPAT 계산 결과."""

    value: float
    operating_income: float
    tax: TaxRateResult
    inputs: Mapping[str, float | None]
    sources: Mapping[str, Source]


def tax_rate_for_nopat(
    *,
    tax_rate: float | None = None,
    income_tax: float | None = None,
    pretax_income: float | None = None,
    fiscal_year: int | None = None,
    statutory_rate: float | None = None,
) -> TaxRateResult:
    """NOPAT 세율을 정한다.

    우선순위: 입력 세율 → 유효세율(법인세비용/세전이익) → 법정세율.
    유효세율이 0% 미만·60% 초과이거나 세전이익 ≤ 0이면 법정세율로 대체하고 경고를 남긴다.
    법정세율은 statutory_rate를 주면 그 값, 아니면 fiscal_year의 세율표 값을 쓴다.

    Raises:
        ValueError: 법정세율이 필요한데 statutory_rate와 fiscal_year가 모두 없을 때.
    """
    if tax_rate is not None:
        return TaxRateResult(tax_rate, "input", None)

    def statutory(warning: str, eff: float | None = None) -> TaxRateResult:
        if statutory_rate is not None:
            rate = statutory_rate
        elif fiscal_year is not None:
            rate = statutory_tax_rate(fiscal_year)
        else:
            raise ValueError(f"{warning}: 법정세율이 필요함, fiscal_year 또는 statutory_rate를 입력")
        return TaxRateResult(rate, "statutory", eff, (f"{warning}: 법정세율 {rate:.1%} 사용",))

    if income_tax is None or pretax_income is None:
        return statutory("법인세·세전이익 미입력")
    if pretax_income <= 0:
        return statutory("세전이익 ≤ 0")
    eff = income_tax / pretax_income
    lo, hi = EFFECTIVE_RATE_BOUNDS
    if not lo <= eff <= hi:
        return statutory(f"유효세율 {eff:.1%}가 {lo:.0%}~{hi:.0%} 밖", eff)
    return TaxRateResult(eff, "effective", eff)


def nopat(
    operating_income: float,
    *,
    tax_rate: float | None = None,
    income_tax: float | None = None,
    pretax_income: float | None = None,
    fiscal_year: int | None = None,
    statutory_rate: float | None = None,
    sources: Mapping[str, Source] | None = None,
) -> NopatResult:
    """NOPAT = 영업이익 × (1 − 세율). 세율 결정은 tax_rate_for_nopat 참고."""
    src = resolve_sources(
        ("operating_income", "tax_rate", "income_tax", "pretax_income", "fiscal_year",
         "statutory_rate"), sources
    )
    tax = tax_rate_for_nopat(
        tax_rate=tax_rate, income_tax=income_tax, pretax_income=pretax_income,
        fiscal_year=fiscal_year, statutory_rate=statutory_rate,
    )
    inputs = {
        "operating_income": operating_income, "tax_rate": tax_rate, "income_tax": income_tax,
        "pretax_income": pretax_income, "fiscal_year": fiscal_year, "statutory_rate": statutory_rate,
    }
    return NopatResult(operating_income * (1 - tax.rate), operating_income, tax, inputs, src)


@dataclass(frozen=True)
class InvestedCapitalInput:
    """한 시점(기말)의 투하자본 항목. 없는 항목은 None(0으로 두지 않는다).

    조달 측: 자본총계(비지배지분 포함) + 이자부부채.
    차감: 분류가 "nonoperating"인 자산 항목.

    Attributes:
        total_equity: 자본총계(비지배지분 포함).
        short_term_borrowings: 단기차입금(유동성장기부채 포함).
        long_term_borrowings: 장기차입금.
        bonds: 사채.
        lease_liabilities: 리스부채.
        cash: 현금및현금성자산.
        short_term_investments: 단기금융상품.
        investments_in_associates: 관계기업·공동기업 투자.
        long_term_financial_assets: 장기금융자산. 담보·사용제한 예금처럼 영업 관련이 사업보고서로 확인되는
            금액은 빼고 넣고, 그 금액은 other_assets에 넣어 classification으로 "operating"을 준다.
        other_assets: 그 밖에 분류할 자산 항목(이름 → 금액). 분류 기본값은 "nonoperating".
        other_debt: 그 밖의 이자부부채(이름 → 금액). 예: 상환전환우선주부채. 표준 항목 누락 판단에는 쓰지 않는다.
    """

    total_equity: float | None
    short_term_borrowings: float | None = None
    long_term_borrowings: float | None = None
    bonds: float | None = None
    lease_liabilities: float | None = None
    cash: float | None = None
    short_term_investments: float | None = None
    investments_in_associates: float | None = None
    long_term_financial_assets: float | None = None
    other_assets: Mapping[str, float] = field(default_factory=dict)
    other_debt: Mapping[str, float] = field(default_factory=dict)


_DEBT_FIELDS = ("short_term_borrowings", "long_term_borrowings", "bonds", "lease_liabilities")
_ASSET_FIELDS = ("cash", "short_term_investments", "investments_in_associates", "long_term_financial_assets")
ASSET_FIELDS = _ASSET_FIELDS
"""분류 대상 표준 자산 항목."""


@dataclass(frozen=True)
class InvestedCapitalResult:
    """투하자본 계산 결과.

    Attributes:
        value: 투하자본. total_equity가 없으면 None.
        equity: 자본총계.
        debt: 이자부부채 항목별 금액(입력된 것만).
        nonoperating: 차감한 비영업자산 항목별 금액.
        operating_assets_kept: 영업자산으로 분류해 차감하지 않은 항목.
        missing: 입력되지 않은 표준 항목. 비어 있지 않으면 value는 불완전하다.
        classification: 적용한 자산 분류.
    """

    value: float | None
    equity: float | None
    debt: Mapping[str, float]
    nonoperating: Mapping[str, float]
    operating_assets_kept: Mapping[str, float]
    missing: tuple[str, ...]
    classification: Mapping[str, Classification]
    sources: Mapping[str, Source]
    reason: str | None = None

    @property
    def complete(self) -> bool:
        """표준 항목이 모두 입력됐는지."""
        return not self.missing


def invested_capital(
    x: InvestedCapitalInput,
    *,
    classification: Mapping[str, Classification] | None = None,
    is_financial: bool = False,
    sources: Mapping[str, Source] | None = None,
) -> InvestedCapitalResult:
    """조달 측 투하자본 = 자본총계 + 이자부부채 − 비영업자산.

    Args:
        x: 항목 금액.
        classification: 자산 항목 분류 덮어쓰기. 예: {"cash": "operating"}(영업 필요 현금).
        is_financial: 금융업이면 계산하지 않고 사유를 돌려준다.
        sources: 항목별 출처.
    """
    names = [f.name for f in fields(InvestedCapitalInput) if f.name not in ("other_assets", "other_debt")]
    src = resolve_sources([*names, *x.other_assets, *x.other_debt], sources)
    cls: dict[str, Classification] = {
        **DEFAULT_ASSET_CLASSIFICATION,
        **{k: "nonoperating" for k in x.other_assets},
        **(classification or {}),
    }
    unknown = set(classification or {}) - set(_ASSET_FIELDS) - set(x.other_assets)
    if unknown:
        raise ValueError(f"분류할 수 없는 항목: {sorted(unknown)}")
    if is_financial:
        return InvestedCapitalResult(None, x.total_equity, {}, {}, {}, (), cls, src, REASON_FINANCIAL)

    missing = tuple(n for n in names if getattr(x, n) is None)
    debt = {n: getattr(x, n) for n in _DEBT_FIELDS if getattr(x, n) is not None}
    debt.update(x.other_debt)
    assets = {n: getattr(x, n) for n in _ASSET_FIELDS if getattr(x, n) is not None}
    assets.update(x.other_assets)
    nonop = {k: v for k, v in assets.items() if cls[k] == "nonoperating"}
    kept = {k: v for k, v in assets.items() if cls[k] == "operating"}

    if x.total_equity is None:
        return InvestedCapitalResult(
            None, None, debt, nonop, kept, missing, cls, src, "자본총계 미입력: 투하자본 계산 불가"
        )
    value = x.total_equity + sum(debt.values()) - sum(nonop.values())
    return InvestedCapitalResult(value, x.total_equity, debt, nonop, kept, missing, cls, src)


@dataclass(frozen=True)
class RoicResult:
    """ROIC 계산 결과."""

    value: float | None
    nopat: NopatResult | None
    ic_begin: InvestedCapitalResult | None
    ic_end: InvestedCapitalResult | None
    avg_invested_capital: float | None
    missing: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    reason: str | None = None


def roic(
    nopat_result: NopatResult,
    ic_end: InvestedCapitalResult,
    ic_begin: InvestedCapitalResult | None = None,
    *,
    is_financial: bool = False,
) -> RoicResult:
    """ROIC = NOPAT / 평균 투하자본.

    기초 투하자본이 없으면 기말 값을 쓰고 경고를 남긴다. 평균 투하자본 ≤ 0이면 None.
    투하자본에 누락 항목이 있으면 missing에 모아 돌려준다(값은 계산하되 불완전 표시).
    """
    if is_financial:
        return RoicResult(None, nopat_result, ic_begin, ic_end, None, (), (), REASON_FINANCIAL)
    warnings: list[str] = list(nopat_result.tax.warnings)
    if ic_end.value is None:
        return RoicResult(None, nopat_result, ic_begin, ic_end, None, ic_end.missing,
                          tuple(warnings), ic_end.reason or "기말 투하자본 없음")
    if ic_begin is None or ic_begin.value is None:
        warnings.append("기초 투하자본 없음: 기말 값으로 평균 대체")
        avg = ic_end.value
    else:
        avg = (ic_begin.value + ic_end.value) / 2
    missing = tuple(dict.fromkeys(
        [f"기말:{m}" for m in ic_end.missing]
        + ([f"기초:{m}" for m in ic_begin.missing] if ic_begin is not None else [])
    ))
    if missing:
        warnings.append(f"투하자본 누락 항목 {len(missing)}개: 결과가 불완전함")
    if avg <= 0:
        return RoicResult(None, nopat_result, ic_begin, ic_end, avg, missing, tuple(warnings),
                          "평균 투하자본 ≤ 0: ROIC 계산 불가")
    return RoicResult(nopat_result.value / avg, nopat_result, ic_begin, ic_end, avg, missing,
                      tuple(warnings))
