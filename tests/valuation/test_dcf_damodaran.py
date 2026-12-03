"""공개 예제 대조: Damodaran fcffsimpleginzu.xlsx.

입력 스칼라에서 연도별 동인(성장률·이익률·세율·WACC)을 파일에 적힌 규칙대로 만든 뒤,
맥킨지 틀로 직접 구현한 run_dcf 결과를 Damodaran 스프레드시트의 계산값과 대조한다.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from screener.valuation.dcf import DcfInput, run_dcf

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "damodaran_fcffsimpleginzu.yaml"


@pytest.fixture(scope="module")
def fx() -> dict:
    return yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))


def _linear(start: float, end: float, steps: int = 5) -> list[float]:
    """start에서 end까지 steps등분한 뒤 1..steps번째 값."""
    return [start + (end - start) * k / steps for k in range(1, steps + 1)]


def _paths(i: dict) -> dict[str, list[float]]:
    rf = i["riskfree"]
    stable_wacc = rf + i["mature_market_erp"]
    growth = [i["growth_year1"]] + [i["growth_years2_5"]] * 4
    growth += _linear(growth[-1], rf)
    cy, tgt, m1 = i["margin_convergence_year"], i["target_margin"], i["margin_year1"]
    margin = [m1] + [tgt - (tgt - m1) / cy * (cy - t) if t <= cy else tgt for t in range(2, 11)]
    tax = [i["effective_tax"]] * 5 + _linear(i["effective_tax"], i["marginal_tax"])
    wacc = [i["initial_wacc"]] * 5 + _linear(i["initial_wacc"], stable_wacc)
    s2c = [i["sales_to_capital_1_5"]] * 5 + [i["sales_to_capital_6_10"]] * 5
    return {"growth": growth, "margin": margin, "tax": tax, "wacc": wacc, "s2c": s2c,
            "stable_wacc": stable_wacc}


def _input(fx: dict) -> DcfInput:
    i = fx["inputs"]
    p = _paths(i)
    return DcfInput(
        base_revenue=i["revenue"],
        base_invested_capital=i["book_equity"] + i["book_debt"] - i["cash"],
        revenue_growth=p["growth"], operating_margin=p["margin"], reinvestment=p["s2c"],
        reinvestment_mode="sales_to_capital", reinvestment_lag=1,
        tax_rate=p["tax"], wacc=p["wacc"], terminal_wacc=p["stable_wacc"],
        terminal_growth=i["riskfree"], ronic=p["wacc"][-1],
        nonoperating_assets=i["nonoperating_assets"], net_debt=i["book_debt"] - i["cash"],
        minority_interest=i["minority_interests"], shares=i["shares"],
    )


def test_input_paths_match_sheet(fx):
    """입력 준비 단계: 규칙으로 만든 연도별 동인이 시트의 값과 같다."""
    p = _paths(fx["inputs"])
    e = fx["expected"]
    for name, key in (("growth", "growth"), ("margin", "margin"), ("tax", "tax_rate"), ("wacc", "wacc")):
        assert p[name] == pytest.approx(e[key], rel=1e-12), name
    assert p["stable_wacc"] == pytest.approx(e["terminal_wacc"], rel=1e-12)


def test_yearly_values_match(fx):
    res = run_dcf(_input(fx))
    y, e = res.years, fx["expected"]
    tol = fx["tolerance"]["rel"]
    pairs = [("revenue", "revenues"), ("ebit", "ebit"), ("nopat", "nopat"),
             ("net_investment", "reinvestment"), ("fcf", "fcff"),
             ("discount_factor", "discount_factor"), ("pv_fcf", "pv_fcff"),
             ("invested_capital", "invested_capital")]
    for ours, theirs in pairs:
        assert y[ours].tolist() == pytest.approx(e[theirs], rel=tol), ours


def test_valuation_matches(fx):
    res = run_dcf(_input(fx))
    e = fx["expected"]
    tol = fx["tolerance"]["rel"]
    tw, g = e["terminal_wacc"], fx["inputs"]["riskfree"]
    # Damodaran의 잔존 현금흐름 = 우리 NOPAT_{N+1} × (1 − g/RONIC)
    assert res.continuing_value * (tw - g) == pytest.approx(e["terminal_cash_flow"], rel=tol)
    assert res.continuing_value == pytest.approx(e["terminal_value"], rel=tol)
    assert res.pv_continuing_value == pytest.approx(e["pv_terminal_value"], rel=tol)
    assert res.pv_fcf == pytest.approx(e["pv_fcff_sum"], rel=tol)
    assert res.enterprise_value == pytest.approx(e["value_of_operating_assets"], rel=tol)
    assert res.equity_value == pytest.approx(e["value_of_equity"], rel=tol)
    assert res.per_share == pytest.approx(e["value_per_share"], rel=tol)


def test_ep_matches_dcf_on_public_example(fx):
    """구조 검증: 연도별 WACC·세율이 달라도 EP 방식 = DCF."""
    res = run_dcf(_input(fx))
    assert res.enterprise_value_ep == pytest.approx(res.enterprise_value, rel=1e-10)
