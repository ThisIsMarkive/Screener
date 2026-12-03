"""DCF 엔진 테스트. 공개 예제(Damodaran) 대조는 파일 확정 후 추가."""

from __future__ import annotations

import math
import random
from dataclasses import replace

import pytest

from screener.valuation.dcf import DcfInput, continuing_value_kvd, dcf_sensitivity, run_dcf


def _x(**kw) -> DcfInput:
    base = dict(
        base_revenue=1000.0, base_invested_capital=500.0,
        revenue_growth=[0.10, 0.08, 0.06, 0.05, 0.04],
        operating_margin=[0.20, 0.19, 0.18, 0.18, 0.18],
        reinvestment=[2.0, 2.0, 2.1, 2.1, 2.2],
        tax_rate=0.25, wacc=0.09, terminal_growth=0.02, ronic=0.12,
        nonoperating_assets=100.0, net_debt=300.0, minority_interest=50.0, shares=10.0,
    )
    base.update(kw)
    return DcfInput(**base)


def test_hand_example_one_year():
    """1년 예측: 매출 1000→1100, 이익률 20%, 세율 25% → NOPAT 165.
    회전율 2 → 투하자본 550, 순투자 50, FCF 115.
    WACC 10%, g 2%, RONIC 15%: NOPAT_2 = 168.3, CV = 168.3 × (1 − 2/15) / 0.08 = 1823.25.
    EV = (115 + 1823.25) / 1.1.
    """
    x = _x(revenue_growth=[0.10], operating_margin=[0.20], reinvestment=[2.0], wacc=0.10,
           ronic=0.15, nonoperating_assets=0.0, net_debt=0.0, minority_interest=0.0)
    res = run_dcf(x)
    y = res.years.iloc[0]
    assert (y["revenue"], y["nopat"], y["invested_capital"], y["fcf"]) == pytest.approx(
        (1100, 165, 550, 115))
    assert res.continuing_value == pytest.approx(1823.25)
    assert res.enterprise_value == pytest.approx((115 + 1823.25) / 1.1, abs=1e-9)
    assert res.per_share == pytest.approx(res.enterprise_value / 10)


def test_dcf_equals_ep_random():
    rng = random.Random(3)
    for _ in range(200):
        n = rng.randint(1, 10)
        mode = rng.choice(["turnover", "sales_to_capital", "reinvestment_rate"])
        w = rng.uniform(0.05, 0.14)
        x = _x(
            revenue_growth=[rng.uniform(-0.1, 0.3) for _ in range(n)],
            operating_margin=[rng.uniform(-0.05, 0.35) for _ in range(n)],
            reinvestment=[rng.uniform(0.5, 4.0) if mode != "reinvestment_rate"
                          else rng.uniform(-0.2, 0.8) for _ in range(n)],
            reinvestment_mode=mode, wacc=w, terminal_growth=rng.uniform(-0.01, w - 0.005),
            ronic=rng.uniform(0.03, 0.3), base_invested_capital=rng.uniform(100, 2000),
        )
        res = run_dcf(x)
        assert res.enterprise_value_ep == pytest.approx(res.enterprise_value, rel=1e-8, abs=1e-8)


def test_ronic_equals_wacc():
    res = run_dcf(_x(ronic=0.09))
    assert res.continuing_value == pytest.approx(res.nopat_next / 0.09, rel=1e-12)
    # 같은 조건에서 g를 바꿔도 잔존가치는 NOPAT_{N+1}/WACC (NOPAT_{N+1} 자체만 g에 따라 변함)
    for g in (0.0, 0.01, 0.03):
        r = run_dcf(_x(ronic=0.09, terminal_growth=g))
        assert r.continuing_value == pytest.approx(r.nopat_next / 0.09, rel=1e-12)


def test_g_ge_wacc_raises():
    with pytest.raises(ValueError, match="g ≥ WACC"):
        _x(terminal_growth=0.09)
    with pytest.raises(ValueError, match="g ≥ WACC"):
        continuing_value_kvd(100.0, 0.10, 0.12, 0.09)


def test_input_validation():
    with pytest.raises(ValueError, match="길이"):
        _x(operating_margin=[0.2])
    with pytest.raises(ValueError, match="RONIC"):
        _x(ronic=0.0)
    with pytest.raises(ValueError):
        _x(reinvestment=[2.0, 0.0, 2.0, 2.0, 2.0])


def test_reinvestment_modes_consistent():
    """IC_0 = 매출_0 / 회전율이고 회전율이 일정하면 turnover와 sales_to_capital이 같다."""
    a = run_dcf(_x(reinvestment=[2.0] * 5, base_invested_capital=500.0))
    b = run_dcf(_x(reinvestment=[2.0] * 5, base_invested_capital=500.0,
                   reinvestment_mode="sales_to_capital"))
    assert a.enterprise_value == pytest.approx(b.enterprise_value, rel=1e-12)
    c = run_dcf(_x(reinvestment=[0.3] * 5, reinvestment_mode="reinvestment_rate"))
    y = c.years
    assert (y["net_investment"] / y["nopat"]).tolist() == pytest.approx([0.3] * 5)


def test_equity_bridge_and_outputs():
    res = run_dcf(_x())
    assert res.equity_value == pytest.approx(res.enterprise_value + 100 - 300 - 50)
    assert res.per_share == pytest.approx(res.equity_value / 10)
    assert res.continuing_value_share == pytest.approx(res.pv_continuing_value / res.enterprise_value)
    assert len(res.years) == 5 and {"fcf", "roic", "economic_profit"} <= set(res.years.columns)
    assert run_dcf(_x(shares=None)).per_share is None
    assert res.inputs.sources["wacc"] == "user"
    assert _x(sources={"wacc": "derived"}).sources["wacc"] == "derived"


def test_sensitivity():
    s = dcf_sensitivity(_x(), [0.08, 0.09, 0.10], [0.0, 0.02, 0.09])
    assert s.values.shape == (3, 3)
    assert math.isnan(s.values.loc[0.08, 0.09]) and "g ≥ WACC" in s.reasons.loc[0.08, 0.09]
    assert s.reasons.loc[0.10, 0.02] is None
    assert s.values.loc[0.09, 0.02] == pytest.approx(run_dcf(_x()).per_share)
    assert s.values.loc[0.08, 0.02] > s.values.loc[0.10, 0.02]


def test_default_forecast_tax_rate():
    x = DcfInput(base_revenue=1000.0, base_invested_capital=500.0, revenue_growth=[0.1],
                 operating_margin=[0.2], reinvestment=[2.0], wacc=0.09, terminal_growth=0.02,
                 ronic=0.12)
    assert x.tax_rate == 0.275
    assert run_dcf(x).years["nopat"].iat[0] == pytest.approx(1100 * 0.2 * (1 - 0.275))


def test_per_year_rates_and_lag_keep_ep_identity():
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(1, 10)
        waccs = [rng.uniform(0.05, 0.13) for _ in range(n)]
        tw = rng.uniform(0.06, 0.12)
        x = _x(
            revenue_growth=[rng.uniform(-0.1, 0.3) for _ in range(n)],
            operating_margin=[rng.uniform(0.0, 0.3) for _ in range(n)],
            reinvestment=[rng.uniform(0.5, 4.0) for _ in range(n)],
            reinvestment_mode="sales_to_capital", reinvestment_lag=rng.choice([0, 1]),
            tax_rate=[rng.uniform(0.1, 0.3) for _ in range(n)], wacc=waccs, terminal_wacc=tw,
            terminal_growth=rng.uniform(-0.01, tw - 0.005), ronic=rng.uniform(0.04, 0.3),
        )
        res = run_dcf(x)
        assert res.enterprise_value_ep == pytest.approx(res.enterprise_value, rel=1e-8, abs=1e-8)
        assert res.years["discount_factor"].iat[-1] == pytest.approx(
            math.prod(1 / (1 + w) for w in waccs), rel=1e-12)


def test_lag_and_terminal_wacc():
    # 시차 1: 1년차 순투자 = (매출_2 − 매출_1) / s2c
    x = _x(reinvestment=[2.0] * 5, reinvestment_mode="sales_to_capital", reinvestment_lag=1)
    y = run_dcf(x).years
    assert y["net_investment"].iat[0] == pytest.approx((y["revenue"].iat[1] - y["revenue"].iat[0]) / 2)
    last = y["revenue"].iat[-1]
    assert y["net_investment"].iat[-1] == pytest.approx((last * 1.02 - last) / 2)
    # 잔존 WACC를 따로 주면 잔존가치 할인율만 바뀐다
    a, b = run_dcf(_x()), run_dcf(_x(terminal_wacc=0.10))
    assert a.pv_fcf == pytest.approx(b.pv_fcf)
    assert b.continuing_value < a.continuing_value
    with pytest.raises(ValueError, match="시차"):
        _x(reinvestment_lag=1)  # turnover 방식에서는 불가
    with pytest.raises(ValueError, match="길이"):
        _x(wacc=[0.09, 0.09])
    with pytest.raises(ValueError, match="g ≥ WACC"):
        _x(terminal_wacc=0.02)


def test_defaults_are_mckinsey_convention():
    """기본값: 재투자 시차 없음, 잔존 할인율 = 마지막 연도 WACC(Damodaran 관례는 옵션)."""
    x = _x()
    assert x.reinvestment_lag == 0 and x.terminal_wacc is None
    assert x.reinvestment_mode == "turnover"
    assert x.terminal_rate == x.wacc_path[-1]
    s = _x(reinvestment=[2.0] * 5, reinvestment_mode="sales_to_capital")
    assert s.reinvestment_lag == 0
    y = run_dcf(s).years
    assert y["net_investment"].iat[0] == pytest.approx((y["revenue"].iat[0] - 1000.0) / 2)
