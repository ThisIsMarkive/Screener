"""WACC.

- 자기자본비용 = 무위험금리 + 베타 × 시장위험프리미엄 (CAPM)
- 베타: 주가·지수 수익률 OLS 회귀(주간 또는 월간), 또는 입력값
- 세후 타인자본비용 = 이자비용 / 평균 이자부부채 × (1 − 세율), 또는 입력값
- 가중치: 자기자본 = 시가총액, 타인자본 = 순차입금(장부가)

순차입금이 음수(순현금)일 때 규칙:
  타인자본 가중치를 0으로 두어 WACC = 자기자본비용으로 하고 경고를 남긴다.
  순현금을 음의 가중치로 넣으면 WACC가 자기자본비용보다 커지는 등 해석이 어려워지기 때문이다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from screener.valuation._types import Source, resolve_sources

@dataclass(frozen=True)
class BetaResult:
    """베타 회귀 결과.

    Attributes:
        beta: 기울기.
        alpha: 절편(기간 수익률 단위).
        r_squared: 결정계수.
        stderr: 베타 표준오차.
        n: 관측 수(수익률 개수).
        freq: "W" 또는 "M".
        start, end: 사용한 가격 기간.
    """

    beta: float
    alpha: float
    r_squared: float
    stderr: float
    n: int
    freq: str
    start: pd.Timestamp
    end: pd.Timestamp


def estimate_beta(
    stock_prices: pd.Series,
    index_prices: pd.Series,
    *,
    freq: Literal["W", "M"] = "W",
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    min_obs: int = 24,
) -> BetaResult:
    """주가와 지수의 기간 수익률을 회귀해 베타를 구한다.

    Args:
        stock_prices: 일별(또는 더 촘촘한) 종가. DatetimeIndex.
        index_prices: 같은 형식의 지수 종가.
        freq: "W"(주말 금요일 기준) 또는 "M"(월말).
        start, end: 사용할 기간.
        min_obs: 최소 수익률 개수. 미만이면 ValueError.
    """
    if freq not in ("W", "M"):
        raise ValueError(f"freq는 'W' 또는 'M': {freq}")
    prices = pd.concat({"s": stock_prices, "m": index_prices}, axis=1).sort_index()
    if start is not None or end is not None:
        prices = prices.loc[start:end]
    rule = "W-FRI" if freq == "W" else "ME"
    period = prices.resample(rule).last().dropna()
    rets = period.pct_change().dropna()
    if len(rets) < min_obs:
        raise ValueError(f"수익률 관측 {len(rets)}개 < 최소 {min_obs}개")
    reg = stats.linregress(rets["m"].to_numpy(), rets["s"].to_numpy())
    return BetaResult(
        beta=float(reg.slope), alpha=float(reg.intercept), r_squared=float(reg.rvalue**2),
        stderr=float(reg.stderr), n=len(rets), freq=freq,
        start=prices.index.min(), end=prices.index.max(),
    )


def cost_of_equity(risk_free: float, beta: float, mrp: float) -> float:
    """CAPM 자기자본비용 = rf + β × MRP."""
    return risk_free + beta * mrp


def pretax_cost_of_debt(
    interest_expense: float, debt_begin: float | None, debt_end: float
) -> float | None:
    """세전 타인자본비용 = 이자비용 / 평균 이자부부채. 평균 부채 ≤ 0이면 None."""
    avg = debt_end if debt_begin is None else (debt_begin + debt_end) / 2
    if avg <= 0:
        return None
    return interest_expense / avg


@dataclass(frozen=True)
class WaccResult:
    """WACC 계산 결과와 모든 입력.

    Attributes:
        value: WACC.
        cost_of_equity: 자기자본비용.
        after_tax_cost_of_debt: 세후 타인자본비용(없으면 None).
        weight_equity, weight_debt: 가중치(합 1).
        inputs: 입력값.
        sources: 입력별 출처("auto"/"user"/"derived").
        warnings: 경고.
    """

    value: float
    cost_of_equity: float
    after_tax_cost_of_debt: float | None
    weight_equity: float
    weight_debt: float
    inputs: Mapping[str, float | None]
    sources: Mapping[str, Source]
    warnings: tuple[str, ...]


def wacc(
    *,
    risk_free: float,
    beta: float,
    mrp: float,
    market_cap: float,
    net_debt: float,
    tax_rate: float,
    pretax_cost_of_debt: float | None = None,
    after_tax_cost_of_debt: float | None = None,
    sources: Mapping[str, Source] | None = None,
) -> WaccResult:
    """WACC = E/(D+E)·ke + D/(D+E)·kd·(1−t).

    타인자본비용은 세후 값(after_tax_cost_of_debt)을 직접 주거나
    세전 값(pretax_cost_of_debt)을 주면 (1 − tax_rate)를 곱한다. 둘 다 주면 세후 값을 쓴다.

    Args:
        risk_free: 무위험금리(국고채 10년, ECOS).
        beta: 베타(estimate_beta 결과 또는 입력값).
        mrp: 시장위험프리미엄(사용자 입력).
        market_cap: 시가총액.
        net_debt: 순차입금(장부가) = 이자부부채 − 현금성자산.
        tax_rate: 한계세율.
        sources: 입력별 출처.

    Raises:
        ValueError: 시가총액 ≤ 0, 순차입금 > 0인데 타인자본비용 미입력.
    """
    names = ("risk_free", "beta", "mrp", "market_cap", "net_debt", "tax_rate",
             "pretax_cost_of_debt", "after_tax_cost_of_debt")
    src = resolve_sources(names, sources)
    inputs = {
        "risk_free": risk_free, "beta": beta, "mrp": mrp, "market_cap": market_cap,
        "net_debt": net_debt, "tax_rate": tax_rate,
        "pretax_cost_of_debt": pretax_cost_of_debt, "after_tax_cost_of_debt": after_tax_cost_of_debt,
    }
    if market_cap <= 0:
        raise ValueError(f"시가총액 ≤ 0: {market_cap}")
    warnings: list[str] = []
    ke = cost_of_equity(risk_free, beta, mrp)

    kd_at: float | None
    if after_tax_cost_of_debt is not None:
        kd_at = after_tax_cost_of_debt
    elif pretax_cost_of_debt is not None:
        kd_at = pretax_cost_of_debt * (1 - tax_rate)
    else:
        kd_at = None

    debt = net_debt
    if net_debt < 0:
        warnings.append("순현금(순차입금 < 0): 타인자본 가중치 0, WACC = 자기자본비용")
        debt = 0.0
    if debt != 0 and kd_at is None:
        raise ValueError("순차입금이 0이 아닌데 타인자본비용이 없음")
    total = market_cap + debt
    we, wd = market_cap / total, debt / total
    value = we * ke + (wd * kd_at if wd != 0 else 0.0)
    for name, v in (("risk_free", risk_free), ("mrp", mrp), ("tax_rate", tax_rate)):
        if abs(v) > 1:
            warnings.append(f"단위 의심: {name} = {v} (소수가 아닌 % 값일 수 있음)")
    if not np.isfinite(value):
        raise ValueError("WACC가 유한하지 않음")
    return WaccResult(value, ke, kd_at, we, wd, inputs, src, tuple(warnings))
