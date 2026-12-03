"""정당 배수·역산 엔진 테스트."""

from __future__ import annotations

import math
import random

import pytest

from screener.valuation.multiples import (
    REASON_G_GE_R,
    REASON_PBR_ONE,
    REASON_ROE_NONPOSITIVE,
    REASON_ROE_ZERO,
    WARN_PER_NEGATIVE_ROE,
    WARN_ROE_LT_G,
    WARN_ROE_NEGATIVE,
    implied_growth_from_per,
    implied_roe,
    justified_pbr,
    justified_per,
    sensitivity_grid,
)


def _random_cases(n: int = 200, seed: int = 0):
    rng = random.Random(seed)
    for _ in range(n):
        r = rng.uniform(0.04, 0.15)
        g = rng.uniform(-0.02, r - 0.005)
        roe = rng.uniform(0.01, 0.30)
        yield roe, r, g


# --- 항등식 ---------------------------------------------------------------

@pytest.mark.parametrize("g", [-0.01, 0.0, 0.02, 0.05, 0.085])
def test_roe_equals_r_gives_pbr_one(g):
    assert justified_pbr(0.09, 0.09, g).value == pytest.approx(1.0, abs=1e-12)


def test_per_equals_pbr_over_roe():
    for roe, r, g in _random_cases():
        pbr = justified_pbr(roe, r, g).value
        per = justified_per(roe, r, g).value
        assert per == pytest.approx(pbr / roe, rel=1e-12)


def test_implied_roe_roundtrip():
    for roe, r, g in _random_cases():
        pbr = justified_pbr(roe, r, g).value
        assert abs(implied_roe(pbr, r, g).value - roe) < 1e-12


def test_implied_growth_roundtrip():
    for roe, r, g in _random_cases():
        if math.isclose(roe, r, rel_tol=1e-6) or roe <= g:
            continue  # PBR = 1 근처는 g 미정, ROE ≤ g면 정당 PER ≤ 0이라 역산 대상 아님
        per = justified_per(roe, r, g).value
        res = implied_growth_from_per(per, roe, r)
        assert res.value == pytest.approx(g, abs=1e-9)


# --- 손계산 예제 -----------------------------------------------------------

def test_hand_example_ganachem():
    """예시 가나화학: ROE 10%, r 9%, g 2% → 정당 PBR 1.1429, PBR 0.48 → 시장 가정 ROE 5.36%."""
    pbr = justified_pbr(0.10, 0.09, 0.02)
    assert pbr.value == pytest.approx(0.08 / 0.07, abs=1e-12)
    assert round(pbr.value, 4) == 1.1429
    assert pbr.warnings == ()
    assert implied_roe(0.48, 0.09, 0.02).value == pytest.approx(0.0536, abs=1e-12)


def test_hand_example_high_roe():
    """ROE 15%, r 10%, g 3% → 정당 PBR 0.12/0.07, 정당 PER 0.8/0.07."""
    assert justified_pbr(0.15, 0.10, 0.03).value == pytest.approx(1.714285714285714, abs=1e-12)
    assert justified_per(0.15, 0.10, 0.03).value == pytest.approx(11.428571428571429, abs=1e-12)


def test_hand_example_no_growth():
    """ROE 5%, r 8%, g 0% → 정당 PBR 0.625, 정당 PER 12.5, PER 12.5에서 역산한 g = 0."""
    assert justified_pbr(0.05, 0.08, 0.0).value == pytest.approx(0.625, abs=1e-12)
    assert justified_per(0.05, 0.08, 0.0).value == pytest.approx(12.5, abs=1e-12)
    assert implied_growth_from_per(12.5, 0.05, 0.08).value == pytest.approx(0.0, abs=1e-12)


# --- 경계 사례 -------------------------------------------------------------

@pytest.mark.parametrize("func,first", [(justified_pbr, 0.1), (justified_per, 0.1), (implied_roe, 1.0)])
@pytest.mark.parametrize("g", [0.09, 0.12])
def test_g_ge_r_raises(func, first, g):
    with pytest.raises(ValueError, match="g ≥ r"):
        func(first, 0.09, g)


def test_roe_below_g_warns_and_keeps_value():
    res = justified_pbr(0.01, 0.09, 0.02)
    assert res.value == pytest.approx(-0.01 / 0.07, abs=1e-12)
    assert WARN_ROE_LT_G in res.warnings


def test_negative_roe():
    pbr = justified_pbr(-0.05, 0.09, 0.02)
    assert pbr.value < 0
    assert WARN_ROE_NEGATIVE in pbr.warnings
    per = justified_per(-0.05, 0.09, 0.02)
    assert per.value is not None
    assert WARN_PER_NEGATIVE_ROE in per.warnings
    assert implied_growth_from_per(10.0, -0.05, 0.09).reason == REASON_ROE_NONPOSITIVE


def test_roe_zero_per_none():
    res = justified_per(0.0, 0.09, 0.02)
    assert res.value is None
    assert res.reason == REASON_ROE_ZERO


def test_implied_growth_pbr_one_undetermined():
    res = implied_growth_from_per(10.0, 0.10, 0.10)  # PER = 1/ROE
    assert res.value is None
    assert res.reason == REASON_PBR_ONE


def test_implied_growth_solution_g_ge_r():
    # g − r = (ROE − r)/(1 − PBR). ROE 15% > r 9%인데 PBR 0.75 < 1이면 해가 g ≥ r.
    res = implied_growth_from_per(5.0, 0.15, 0.09)
    assert res.value is None
    assert "역산한 g ≥ r" in res.reason


def test_implied_growth_high_per_approaches_r():
    # ROE > r, PBR > 1: PER이 커질수록 필요한 g는 r에 가까워진다.
    res = implied_growth_from_per(100.0, 0.15, 0.09)
    assert res.value == pytest.approx((1 - 9.0) / (1 / 0.15 - 100.0), abs=1e-12)
    assert 0.08 < res.value < 0.09


def test_implied_growth_nonpositive_per():
    res = implied_growth_from_per(-5.0, 0.10, 0.09)
    assert res.value is None and "PER ≤ 0" in res.reason


def test_unit_warning():
    res = justified_pbr(10.0, 0.09, 0.02)  # ROE를 % 단위로 넣은 경우
    assert any("단위 의심" in w and "roe" in w for w in res.warnings)


# --- 입력·출처 기록 --------------------------------------------------------

def test_inputs_and_default_sources():
    res = justified_pbr(0.10, 0.09, 0.02)
    assert dict(res.inputs) == {"roe": 0.10, "r": 0.09, "g": 0.02}
    assert dict(res.sources) == {"roe": "user", "r": "user", "g": "user"}


def test_sources_from_caller():
    res = implied_roe(0.48, 0.09, 0.02, sources={"pbr": "auto", "r": "derived"})
    assert dict(res.sources) == {"pbr": "auto", "r": "derived", "g": "user"}


def test_sources_validation():
    with pytest.raises(ValueError, match="알 수 없는 입력"):
        justified_pbr(0.1, 0.09, 0.02, sources={"pbr": "auto"})
    with pytest.raises(ValueError, match="허용되지 않은 source"):
        justified_pbr(0.1, 0.09, 0.02, sources={"roe": "dart"})


# --- 민감도 표 -------------------------------------------------------------

def test_sensitivity_grid_shape_and_values():
    rs = [0.08, 0.09, 0.10]
    gs = [0.0, 0.02, 0.09]
    grid = sensitivity_grid(justified_pbr, rs, gs, roe=0.10)
    assert grid.values.shape == (3, 3)
    assert list(grid.values.index) == rs and list(grid.values.columns) == gs
    assert grid.values.index.name == "r" and grid.values.columns.name == "g"
    assert grid.values.loc[0.09, 0.02] == pytest.approx(0.08 / 0.07, abs=1e-12)
    assert grid.func_name == "justified_pbr"
    assert dict(grid.fixed_inputs) == {"roe": 0.10}


def test_sensitivity_grid_nan_cells_have_reasons():
    grid = sensitivity_grid(justified_pbr, [0.08, 0.09, 0.10], [0.0, 0.02, 0.09], roe=0.10)
    for r in grid.values.index:
        for g in grid.values.columns:
            v = grid.values.loc[r, g]
            reason = grid.reasons.loc[r, g]
            if g >= r:
                assert math.isnan(v) and reason == REASON_G_GE_R
            else:
                assert not math.isnan(v) and reason is None


def test_sensitivity_grid_none_value_reason_and_warnings():
    # ROE = 0 → justified_per가 None → NaN과 사유
    grid = sensitivity_grid(justified_per, [0.09], [0.02], roe=0.0)
    assert math.isnan(grid.values.iat[0, 0])
    assert grid.reasons.iat[0, 0] == REASON_ROE_ZERO
    # ROE < g → 값은 있고 경고 기록
    grid = sensitivity_grid(justified_pbr, [0.09], [0.0, 0.03], roe=0.02)
    assert grid.warnings.loc[0.09, 0.0] == ""
    assert WARN_ROE_LT_G in grid.warnings.loc[0.09, 0.03]
    assert grid.values.loc[0.09, 0.03] < 0


def test_sensitivity_grid_passes_sources_but_not_into_fixed_inputs():
    grid = sensitivity_grid(implied_roe, [0.09], [0.02], pbr=0.48, sources={"pbr": "auto"})
    assert dict(grid.fixed_inputs) == {"pbr": 0.48}
    assert grid.values.iat[0, 0] == pytest.approx(0.0536, abs=1e-12)
