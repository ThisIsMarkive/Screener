"""맥킨지 틀 DCF와 경제적 이익(EP) 방식.

연도 t = 1..N (기말 할인, 할인계수 DF_t = Π_{k≤t} 1/(1+WACC_k)):
  매출_t = 매출_{t−1} × (1 + 성장률_t)
  NOPAT_t = 매출_t × 영업이익률_t × (1 − 세율_t)
  투하자본_t: 재투자 방식에 따라
    - "turnover": 매출_t / 투하자본회전율_t
    - "sales_to_capital": 투하자본_{t−1} + ΔR_t / 매출증가 대비 투하자본_t
        재투자 시차 0이면 ΔR_t = 매출_t − 매출_{t−1},
        시차 1이면 ΔR_t = 매출_{t+1} − 매출_t (올해 투자가 다음 해 매출을 만든다.
        매출_{N+1} = 매출_N × (1 + g))
    - "reinvestment_rate": 투하자본_{t−1} + NOPAT_t × 재투자율_t
  순투자_t = 투하자본_t − 투하자본_{t−1},  FCF_t = NOPAT_t − 순투자_t
  ROIC_t = NOPAT_t / 투하자본_{t−1},  EP_t = NOPAT_t − WACC_t × 투하자본_{t−1}

잔존가치(key value driver, 잔존 WACC = W):
  NOPAT_{N+1} = NOPAT_N × (1 + g)
  CV_N = NOPAT_{N+1} × (1 − g/RONIC) / (W − g)
EP 방식 잔존가치:
  EP_CV_N = EP_{N+1}/W + NOPAT_{N+1}·(g/RONIC)·(RONIC − W) / (W·(W − g)),
  EP_{N+1} = NOPAT_{N+1} − W × 투하자본_N
기업가치(DCF) = Σ FCF_t·DF_t + CV_N·DF_N
기업가치(EP)  = 투하자본_0 + Σ EP_t·DF_t + EP_CV_N·DF_N   (연도별 WACC가 달라도 수학적으로 같다)
주주가치 = 기업가치 + 비영업자산 − 순차입금 − 비지배지분, 주당가치 = 주주가치 / 주식 수

세율과 WACC는 단일 값 또는 연도별 값(길이 N)으로 받는다. 세율 기본값은 예측기간 법정세율 27.5%.

기본값은 맥킨지 방식이다: 재투자 시차 없음(reinvestment_lag=0), 잔존가치 할인율을 따로 두지 않음
(terminal_wacc=None → 마지막 연도 WACC). 1년 시차와 별도 잔존 할인율은 Damodaran 관례로,
공개 예제 대조 테스트에서만 켜는 옵션이다.
Damodaran 모형을 옮기지 않고 맥킨지 틀로 직접 구현했다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import pandas as pd

from screener.valuation._types import Source, resolve_sources
from screener.valuation.roic import FORECAST_TAX_RATE

ReinvestmentMode = Literal["turnover", "sales_to_capital", "reinvestment_rate"]
Rate = float | Sequence[float]

_SOURCE_FIELDS = (
    "base_revenue", "base_invested_capital", "revenue_growth", "operating_margin", "reinvestment",
    "tax_rate", "wacc", "terminal_wacc", "terminal_growth", "ronic", "nonoperating_assets",
    "net_debt", "minority_interest", "shares",
)


def _per_year(name: str, v: Rate, n: int) -> list[float]:
    if isinstance(v, (int, float)):
        return [float(v)] * n
    vals = [float(x) for x in v]
    if len(vals) != n:
        raise ValueError(f"{name} 길이 {len(vals)} ≠ 예측기간 {n}")
    return vals


@dataclass(frozen=True)
class DcfInput:
    """DCF 입력. 비율은 소수, 금액은 같은 통화·단위.

    Attributes:
        base_revenue: 기준연도(0) 매출.
        base_invested_capital: 기준연도 말 투하자본.
        revenue_growth: 예측 연도별 매출성장률(길이 N).
        operating_margin: 연도별 영업이익률(길이 N).
        reinvestment: 연도별 재투자 입력(길이 N). 의미는 reinvestment_mode에 따름.
        wacc: 가중평균자본비용. 단일 값 또는 연도별 값(길이 N).
        terminal_growth: 잔존 성장률 g.
        ronic: 잔존 기간 신규 투자 수익률.
        tax_rate: NOPAT 세율. 단일 값 또는 연도별 값. 기본 27.5%(예측기간 법정세율).
        terminal_wacc: 잔존가치 할인율. None이면 마지막 연도 WACC.
        reinvestment_mode: "turnover" / "sales_to_capital" / "reinvestment_rate".
        reinvestment_lag: sales_to_capital에서 투자와 매출 증가 사이 시차(0 또는 1년).
        nonoperating_assets: 비영업자산.
        net_debt: 순차입금.
        minority_interest: 비지배지분.
        shares: 주식 수(주당가치용, 없으면 None).
        sources: 입력별 출처(기본 "user").
    """

    base_revenue: float
    base_invested_capital: float
    revenue_growth: Sequence[float]
    operating_margin: Sequence[float]
    reinvestment: Sequence[float]
    wacc: Rate
    terminal_growth: float
    ronic: float
    tax_rate: Rate = FORECAST_TAX_RATE
    terminal_wacc: float | None = None
    reinvestment_mode: ReinvestmentMode = "turnover"
    reinvestment_lag: int = 0
    nonoperating_assets: float = 0.0
    net_debt: float = 0.0
    minority_interest: float = 0.0
    shares: float | None = None
    sources: Mapping[str, Source] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", dict(resolve_sources(_SOURCE_FIELDS, self.sources)))
        n = len(self.revenue_growth)
        if n == 0:
            raise ValueError("예측기간이 0년")
        if len(self.operating_margin) != n or len(self.reinvestment) != n:
            raise ValueError(
                f"연도별 입력 길이가 다름: 성장률 {n}, 이익률 {len(self.operating_margin)}, "
                f"재투자 {len(self.reinvestment)}"
            )
        waccs = _per_year("wacc", self.wacc, n)
        _per_year("tax_rate", self.tax_rate, n)
        if any(w <= -1 for w in waccs):
            raise ValueError("WACC ≤ −100%")
        if self.terminal_growth >= self.terminal_rate:
            raise ValueError(f"g ≥ WACC: g={self.terminal_growth}, 잔존 WACC={self.terminal_rate}")
        if self.ronic <= 0:
            raise ValueError(f"RONIC ≤ 0: {self.ronic}")
        if self.reinvestment_mode not in ("turnover", "sales_to_capital", "reinvestment_rate"):
            raise ValueError(f"알 수 없는 재투자 방식: {self.reinvestment_mode}")
        if self.reinvestment_mode != "reinvestment_rate" and any(v <= 0 for v in self.reinvestment):
            raise ValueError("회전율·매출 대비 투하자본 비율은 0보다 커야 함")
        if self.reinvestment_lag not in (0, 1):
            raise ValueError(f"reinvestment_lag는 0 또는 1: {self.reinvestment_lag}")
        if self.reinvestment_lag and self.reinvestment_mode != "sales_to_capital":
            raise ValueError("재투자 시차는 sales_to_capital 방식에서만 쓸 수 있음")

    @property
    def horizon(self) -> int:
        """명시적 예측기간 N."""
        return len(self.revenue_growth)

    @property
    def wacc_path(self) -> list[float]:
        """연도별 WACC."""
        return _per_year("wacc", self.wacc, self.horizon)

    @property
    def tax_path(self) -> list[float]:
        """연도별 세율."""
        return _per_year("tax_rate", self.tax_rate, self.horizon)

    @property
    def terminal_rate(self) -> float:
        """잔존가치 할인율."""
        return self.terminal_wacc if self.terminal_wacc is not None else self.wacc_path[-1]


@dataclass(frozen=True)
class DcfResult:
    """DCF 결과.

    Attributes:
        years: 연도별 표(연도, 매출, 영업이익, 세율, NOPAT, 투하자본, 순투자, FCF, ROIC, WACC, EP,
            할인계수, FCF 현재가치, EP 현재가치).
        pv_fcf: 명시적 예측기간 FCF 현재가치 합.
        continuing_value: 잔존가치(N년 말 시점).
        pv_continuing_value: 잔존가치 현재가치.
        enterprise_value: 기업가치(DCF).
        enterprise_value_ep: 기업가치(EP 방식).
        continuing_value_share: 기업가치 중 잔존가치 현재가치 비중.
        equity_value: 주주가치.
        per_share: 주당가치(주식 수가 없으면 None).
        nopat_next: NOPAT_{N+1}.
        inputs: 입력.
    """

    years: pd.DataFrame
    pv_fcf: float
    continuing_value: float
    pv_continuing_value: float
    enterprise_value: float
    enterprise_value_ep: float
    continuing_value_share: float
    equity_value: float
    per_share: float | None
    nopat_next: float
    inputs: DcfInput
    warnings: tuple[str, ...] = ()


def continuing_value_kvd(nopat_next: float, g: float, ronic: float, wacc: float) -> float:
    """Key value driver 잔존가치 = NOPAT_{N+1}(1 − g/RONIC)/(WACC − g)."""
    if g >= wacc:
        raise ValueError(f"g ≥ WACC: g={g}, WACC={wacc}")
    return nopat_next * (1 - g / ronic) / (wacc - g)


def run_dcf(x: DcfInput) -> DcfResult:
    """DCF와 EP 방식 기업가치를 함께 계산한다."""
    n = x.horizon
    g, ronic, w_term = x.terminal_growth, x.ronic, x.terminal_rate
    waccs, taxes = x.wacc_path, x.tax_path

    revenues = [x.base_revenue]
    for t in range(n):
        revenues.append(revenues[-1] * (1 + x.revenue_growth[t]))
    revenues.append(revenues[-1] * (1 + g))  # 매출_{N+1}: 시차 1 재투자에 씀

    ic_prev = x.base_invested_capital
    df = 1.0
    rows = []
    warnings: list[str] = []
    for t in range(1, n + 1):
        rev, rev_prev = revenues[t], revenues[t - 1]
        ebit = rev * x.operating_margin[t - 1]
        nop = ebit * (1 - taxes[t - 1])
        k = x.reinvestment[t - 1]
        if x.reinvestment_mode == "turnover":
            ic = rev / k
        elif x.reinvestment_mode == "sales_to_capital":
            d_rev = revenues[t + 1] - rev if x.reinvestment_lag else rev - rev_prev
            ic = ic_prev + d_rev / k
        else:
            ic = ic_prev + nop * k
        net_inv = ic - ic_prev
        w = waccs[t - 1]
        df /= 1 + w
        ep = nop - w * ic_prev
        rows.append({
            "year": t, "revenue": rev, "ebit": ebit, "tax_rate": taxes[t - 1], "nopat": nop,
            "invested_capital": ic, "net_investment": net_inv, "fcf": nop - net_inv,
            "roic": nop / ic_prev if ic_prev > 0 else np.nan, "wacc": w, "economic_profit": ep,
            "discount_factor": df, "pv_fcf": (nop - net_inv) * df, "pv_ep": ep * df,
        })
        ic_prev = ic
    years = pd.DataFrame(rows)

    nopat_next = years["nopat"].iat[-1] * (1 + g)
    cv = continuing_value_kvd(nopat_next, g, ronic, w_term)
    df_n = years["discount_factor"].iat[-1]
    pv_fcf = float(years["pv_fcf"].sum())
    ev = pv_fcf + cv * df_n

    ic_n = years["invested_capital"].iat[-1]
    ep_next = nopat_next - w_term * ic_n
    ep_cv = ep_next / w_term + nopat_next * (g / ronic) * (ronic - w_term) / (w_term * (w_term - g))
    ev_ep = x.base_invested_capital + float(years["pv_ep"].sum()) + ep_cv * df_n

    if x.base_invested_capital <= 0:
        warnings.append("기준 투하자본 ≤ 0: 1년차 ROIC 계산 불가")
    if ronic < w_term:
        warnings.append("RONIC < WACC: 잔존 기간 성장이 가치를 줄임")
    if g < 0:
        warnings.append("잔존 성장률 < 0")

    equity = ev + x.nonoperating_assets - x.net_debt - x.minority_interest
    per_share = equity / x.shares if x.shares else None
    return DcfResult(
        years=years, pv_fcf=pv_fcf, continuing_value=cv, pv_continuing_value=cv * df_n,
        enterprise_value=ev, enterprise_value_ep=ev_ep,
        continuing_value_share=(cv * df_n) / ev if ev != 0 else np.nan,
        equity_value=equity, per_share=per_share, nopat_next=nopat_next, inputs=x,
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class DcfSensitivity:
    """WACC × g 민감도. values에서 g ≥ WACC 칸은 NaN, reasons에 사유."""

    values: pd.DataFrame
    reasons: pd.DataFrame
    metric: str


def dcf_sensitivity(
    x: DcfInput,
    wacc_values: Sequence[float],
    g_values: Sequence[float],
    metric: Literal["enterprise_value", "equity_value", "per_share"] = "per_share",
) -> DcfSensitivity:
    """WACC(행) × 잔존 g(열) 민감도 표. 각 칸은 전 기간·잔존 WACC를 그 값으로 둔다."""
    index = pd.Index(list(wacc_values), name="wacc")
    columns = pd.Index(list(g_values), name="g")
    vals = np.full((len(index), len(columns)), np.nan)
    reasons: list[list[str | None]] = [[None] * len(columns) for _ in index]
    for i, w in enumerate(index):
        for j, g in enumerate(columns):
            if g >= w:
                reasons[i][j] = "g ≥ WACC: 잔존가치 해가 없음"
                continue
            v = getattr(run_dcf(replace(x, wacc=w, terminal_wacc=None, terminal_growth=g)), metric)
            if v is None:
                reasons[i][j] = "주식 수 미입력"
            else:
                vals[i, j] = v
    return DcfSensitivity(
        pd.DataFrame(vals, index=index, columns=columns),
        pd.DataFrame(np.array(reasons, dtype=object), index=index, columns=columns, dtype=object),
        metric,
    )
