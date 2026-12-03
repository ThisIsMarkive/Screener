"""ROE 분해(듀퐁) 테스트."""

from __future__ import annotations

import random

import pytest

from screener.valuation.dupont import DupontInput, dupont, dupont_change


def _base(**overrides) -> DupontInput:
    kw = dict(
        net_income=100.0,
        revenue=1000.0,
        assets_begin=1900.0,
        assets_end=2100.0,
        equity_begin=750.0,
        equity_end=850.0,
        nci_begin=20.0,
        nci_end=30.0,
    )
    kw.update(overrides)
    return DupontInput(**kw)


def test_hand_example():
    """NI 100, 매출 1,000, 자산 1,900→2,100, 자본 750→850 → 0.10 × 0.5 × 2.5 = 0.125."""
    res = dupont(_base())
    assert res.margin == pytest.approx(0.10, abs=1e-12)
    assert res.turnover == pytest.approx(0.5, abs=1e-12)
    assert res.leverage == pytest.approx(2.5, abs=1e-12)
    assert res.roe == pytest.approx(0.125, abs=1e-12)
    assert res.warnings == ()


def test_product_equals_roe_random():
    rng = random.Random(1)
    for _ in range(200):
        x = _base(
            net_income=rng.uniform(-200, 300),
            revenue=rng.uniform(100, 5000),
            assets_begin=rng.uniform(500, 5000),
            assets_end=rng.uniform(500, 5000),
            equity_begin=rng.uniform(100, 2000),
            equity_end=rng.uniform(100, 2000),
        )
        res = dupont(x)
        direct = x.net_income / ((x.equity_begin + x.equity_end) / 2)
        assert abs(res.margin * res.turnover * res.leverage - res.roe) < 1e-12
        assert abs(res.roe - direct) < 1e-12


def test_missing_begin_uses_end_with_warning():
    res = dupont(_base(assets_begin=None, equity_begin=None, nci_begin=None))
    assert res.avg_assets == 2100.0 and res.avg_equity == 850.0
    assert any("기초 자산" in w for w in res.warnings)
    assert any("기초 지배주주 자본" in w for w in res.warnings)


def test_nonpositive_equity_returns_none():
    res = dupont(_base(equity_begin=-100.0, equity_end=50.0))
    assert res.roe is None and "자본잠식" in res.reason
    assert res.margin == pytest.approx(0.1)


def test_nonpositive_revenue_returns_none():
    res = dupont(_base(revenue=0.0))
    assert res.roe is None and "매출" in res.reason


# --- 비지배지분 경고 -------------------------------------------------------

def test_nci_below_threshold_no_warning():
    res = dupont(_base(nci_end=90.0))  # 90 / 940 = 9.6%
    assert res.nci_ratio == pytest.approx(90 / 940)
    assert not any("비지배지분" in w for w in res.warnings)


def test_nci_above_threshold_warns():
    res = dupont(_base(nci_end=100.0))  # 100 / 950 = 10.5%
    assert res.nci_ratio == pytest.approx(100 / 950)
    assert any("비지배지분 비중" in w for w in res.warnings)


def test_nci_begin_above_threshold_warns():
    res = dupont(_base(nci_begin=200.0, nci_end=10.0))  # 기초 200 / 950
    assert res.nci_ratio == pytest.approx(200 / 950)
    assert any("비지배지분 비중" in w for w in res.warnings)


def test_nci_threshold_configurable():
    res = dupont(_base(nci_end=50.0), nci_warn_ratio=0.05)  # 50 / 900 = 5.6%
    assert any("비지배지분 비중" in w for w in res.warnings)


def test_nci_missing_warns_check_skipped():
    res = dupont(_base(nci_begin=None, nci_end=None))
    assert res.nci_ratio is None
    assert any("비지배지분 미입력" in w for w in res.warnings)


# --- 입력·출처 -------------------------------------------------------------

def test_inputs_and_sources():
    res = dupont(_base(), sources={"net_income": "auto", "revenue": "auto"})
    assert res.inputs["net_income"] == 100.0
    assert res.sources["net_income"] == "auto"
    assert res.sources["equity_end"] == "user"
    with pytest.raises(ValueError):
        dupont(_base(), sources={"roe": "auto"})


# --- 전년 대비 기여도 ------------------------------------------------------

def test_change_contributions_sum_and_hand_example():
    prev = dupont(_base())  # 0.10 × 0.5 × 2.5
    curr = dupont(_base(net_income=120.0))  # 순이익률만 0.12로 변화
    ch = dupont_change(prev, curr)
    assert ch.delta_roe == pytest.approx(0.025, abs=1e-12)
    assert ch.contributions["margin"] == pytest.approx(0.025, abs=1e-12)
    assert ch.contributions["turnover"] == pytest.approx(0.0, abs=1e-12)
    assert ch.contributions["leverage"] == pytest.approx(0.0, abs=1e-12)


def test_change_contributions_sum_random_including_losses():
    rng = random.Random(2)
    for _ in range(200):
        def rand():
            return dupont(_base(
                net_income=rng.uniform(-300, 300),
                revenue=rng.uniform(100, 5000),
                assets_end=rng.uniform(500, 5000),
                equity_end=rng.uniform(100, 2000),
            ))
        prev, curr = rand(), rand()
        ch = dupont_change(prev, curr)
        assert abs(sum(ch.contributions.values()) - ch.delta_roe) < 1e-12


def test_change_order_independent_symmetry():
    """두 해를 바꾸면 기여도 부호만 바뀐다(Shapley 대칭성)."""
    a = dupont(_base())
    b = dupont(_base(net_income=80.0, revenue=1200.0, equity_end=700.0))
    fwd = dupont_change(a, b).contributions
    back = dupont_change(b, a).contributions
    for k in fwd:
        assert fwd[k] == pytest.approx(-back[k], abs=1e-12)


def test_change_with_uncomputable_year():
    prev = dupont(_base(equity_begin=-100.0, equity_end=50.0))
    ch = dupont_change(prev, dupont(_base()))
    assert ch.delta_roe is None and ch.contributions is None
    assert "전년" in ch.reason
