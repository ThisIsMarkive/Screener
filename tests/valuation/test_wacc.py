"""WACC 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener.valuation.wacc import (
    cost_of_equity,
    estimate_beta,
    pretax_cost_of_debt,
    wacc,
)


def test_hand_example():
    """손계산.
    ke = 3% + 1.2 × 6% = 10.2%.
    kd 세전 = 이자 40 / 평균부채 (900+1100)/2=1000 = 4%, 세후 4% × (1 − 25%) = 3%.
    E = 3000, D = 1000 → 가중치 0.75 / 0.25 → WACC = 0.75×10.2% + 0.25×3% = 8.4%.
    """
    assert cost_of_equity(0.03, 1.2, 0.06) == pytest.approx(0.102)
    kd = pretax_cost_of_debt(40.0, 900.0, 1100.0)
    assert kd == pytest.approx(0.04)
    res = wacc(risk_free=0.03, beta=1.2, mrp=0.06, market_cap=3000.0, net_debt=1000.0,
               tax_rate=0.25, pretax_cost_of_debt=kd)
    assert res.after_tax_cost_of_debt == pytest.approx(0.03)
    assert (res.weight_equity, res.weight_debt) == pytest.approx((0.75, 0.25))
    assert res.value == pytest.approx(0.084, abs=1e-12)
    assert res.warnings == ()


def test_after_tax_input_takes_precedence():
    res = wacc(risk_free=0.03, beta=1.0, mrp=0.05, market_cap=1000.0, net_debt=1000.0,
               tax_rate=0.25, pretax_cost_of_debt=0.10, after_tax_cost_of_debt=0.04)
    assert res.value == pytest.approx(0.5 * 0.08 + 0.5 * 0.04)


def test_net_cash_zero_debt_rule():
    res = wacc(risk_free=0.03, beta=1.0, mrp=0.05, market_cap=1000.0, net_debt=-300.0,
               tax_rate=0.25)
    assert res.weight_debt == 0.0 and res.weight_equity == 1.0
    assert res.value == pytest.approx(res.cost_of_equity)
    assert any("순현금" in w for w in res.warnings)
    with pytest.raises(TypeError):
        wacc(risk_free=0.03, beta=1.0, mrp=0.05, market_cap=1000.0, net_debt=-300.0,
             tax_rate=0.25, net_cash_rule="allow_negative")  # 옵션 제거됨


def test_errors_and_sources():
    with pytest.raises(ValueError, match="타인자본비용"):
        wacc(risk_free=0.03, beta=1.0, mrp=0.05, market_cap=1000.0, net_debt=100.0, tax_rate=0.25)
    with pytest.raises(ValueError, match="시가총액"):
        wacc(risk_free=0.03, beta=1.0, mrp=0.05, market_cap=0.0, net_debt=0.0, tax_rate=0.25)
    res = wacc(risk_free=0.03, beta=1.0, mrp=0.05, market_cap=1000.0, net_debt=0.0,
               tax_rate=0.25, sources={"risk_free": "auto", "beta": "derived"})
    assert res.sources["risk_free"] == "auto" and res.sources["mrp"] == "user"
    assert res.inputs["mrp"] == 0.05
    assert pretax_cost_of_debt(10.0, None, 0.0) is None


def _synthetic_prices(beta: float, freq: str, n_periods: int, seed: int = 0):
    """알려진 베타로 기간 수익률을 만든 뒤 일별 가격처럼 펼친다."""
    rng = np.random.default_rng(seed)
    m = rng.normal(0.002, 0.03, n_periods)
    s = 0.001 + beta * m + rng.normal(0, 0.002, n_periods)
    rule = "W-FRI" if freq == "W" else "ME"
    idx = pd.date_range("2018-01-05", periods=n_periods + 1, freq=rule)
    mp = pd.Series(100 * np.cumprod(np.r_[1, 1 + m]), idx)
    sp = pd.Series(50 * np.cumprod(np.r_[1, 1 + s]), idx)
    # 일별 인덱스로 펼침(각 기간 끝 가격을 그 주/월의 모든 영업일에 채움)
    days = pd.bdate_range(idx[0] - pd.Timedelta(days=4), idx[-1])
    return sp.reindex(days).bfill(), mp.reindex(days).bfill()


@pytest.mark.parametrize("freq,n", [("W", 260), ("M", 60)])
def test_beta_recovers_known_value(freq, n):
    sp, mp = _synthetic_prices(1.3, freq, n)
    res = estimate_beta(sp, mp, freq=freq)
    assert res.beta == pytest.approx(1.3, abs=0.02)
    assert res.n in (n, n - 1)
    assert res.r_squared > 0.95


def test_beta_period_and_min_obs():
    sp, mp = _synthetic_prices(0.8, "W", 260)
    full = estimate_beta(sp, mp, freq="W")
    part = estimate_beta(sp, mp, freq="W", start="2020-01-01", end="2021-12-31")
    assert part.n < full.n
    assert part.start >= pd.Timestamp("2020-01-01")
    with pytest.raises(ValueError, match="최소"):
        estimate_beta(sp, mp, freq="M", start="2020-01-01", end="2020-12-31")
