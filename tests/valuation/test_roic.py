"""ROIC·투하자본 테스트."""

from __future__ import annotations

import pytest

from screener.valuation.roic import (
    FORECAST_TAX_RATE,
    REASON_FINANCIAL,
    statutory_tax_rate,
    InvestedCapitalInput,
    invested_capital,
    nopat,
    roic,
    tax_rate_for_nopat,
)


def _ic(**kw) -> InvestedCapitalInput:
    base = dict(
        total_equity=1000.0,
        short_term_borrowings=100.0,
        long_term_borrowings=200.0,
        bonds=150.0,
        lease_liabilities=50.0,
        cash=180.0,
        short_term_investments=70.0,
        investments_in_associates=100.0,
        long_term_financial_assets=0.0,
    )
    base.update(kw)
    return InvestedCapitalInput(**base)


def test_hand_example():
    """손계산.
    NOPAT: 영업이익 200, 법인세 44 / 세전이익 220 → 유효세율 20% → 160.
    기말 투하자본: 1000 + (100+200+150+50) − (180+70+100) = 1150.
    기초 투하자본: 자본 900, 나머지 동일 → 1050. 평균 1100 → ROIC 160/1100 = 14.545%.
    """
    n = nopat(200.0, income_tax=44.0, pretax_income=220.0)
    assert n.tax.method == "effective" and n.tax.rate == pytest.approx(0.20)
    assert n.value == pytest.approx(160.0)
    end = invested_capital(_ic())
    begin = invested_capital(_ic(total_equity=900.0))
    assert end.value == pytest.approx(1150.0) and begin.value == pytest.approx(1050.0)
    res = roic(n, end, begin)
    assert res.avg_invested_capital == pytest.approx(1100.0)
    assert res.value == pytest.approx(160 / 1100, abs=1e-12)
    assert res.missing == () and res.warnings == ()


def test_missing_items_recorded_not_zeroed():
    x = _ic(lease_liabilities=None, short_term_investments=None)
    res = invested_capital(x)
    assert res.missing == ("lease_liabilities", "short_term_investments")
    assert not res.complete
    assert "lease_liabilities" not in res.debt
    assert res.value == pytest.approx(1000 + 450 - 280)
    r = roic(nopat(100.0, tax_rate=0.2), res)
    assert "기말:lease_liabilities" in r.missing
    assert any("누락" in w for w in r.warnings)
    assert any("기초 투하자본 없음" in w for w in r.warnings)


def test_reclassification_changes_result():
    base = invested_capital(_ic())
    op_cash = invested_capital(_ic(), classification={"cash": "operating"})
    assert op_cash.value == pytest.approx(base.value + 180.0)
    assert op_cash.operating_assets_kept == {"cash": 180.0}
    extra = invested_capital(_ic(other_assets={"투자부동산": 60.0}))
    assert extra.value == pytest.approx(base.value - 60.0)
    kept = invested_capital(_ic(other_assets={"투자부동산": 60.0}),
                            classification={"투자부동산": "operating"})
    assert kept.value == pytest.approx(base.value)
    with pytest.raises(ValueError):
        invested_capital(_ic(), classification={"bonds": "operating"})


@pytest.mark.parametrize(
    "tax,pretax,method",
    [(-10.0, 100.0, "statutory"), (70.0, 100.0, "statutory"), (10.0, -50.0, "statutory"),
     (None, None, "statutory"), (25.0, 100.0, "effective")],
)
def test_tax_rate_fallback(tax, pretax, method):
    t = tax_rate_for_nopat(income_tax=tax, pretax_income=pretax, fiscal_year=2025)
    assert t.method == method
    if method == "statutory":
        assert t.rate == 0.264 and t.warnings
    assert tax_rate_for_nopat(tax_rate=0.22, income_tax=tax, pretax_income=pretax).method == "input"


def test_statutory_rate_table():
    assert statutory_tax_rate(2023) == statutory_tax_rate(2025) == 0.264
    assert statutory_tax_rate(2026) == statutory_tax_rate(2030) == 0.275
    assert FORECAST_TAX_RATE == 0.275
    assert statutory_tax_rate(2018) == statutory_tax_rate(2022) == 0.275
    with pytest.raises(ValueError, match="세율표에 없음"):
        statutory_tax_rate(2017)
    t = tax_rate_for_nopat(income_tax=-5.0, pretax_income=100.0, fiscal_year=2026)
    assert t.method == "statutory" and t.rate == 0.275
    assert tax_rate_for_nopat(income_tax=-5.0, pretax_income=100.0, statutory_rate=0.3).rate == 0.3
    with pytest.raises(ValueError, match="fiscal_year"):
        tax_rate_for_nopat(income_tax=-5.0, pretax_income=100.0)
    # 유효세율이 정상 범위면 연도 없이도 계산
    assert tax_rate_for_nopat(income_tax=20.0, pretax_income=100.0).method == "effective"


def test_financial_not_computed():
    ic = invested_capital(_ic(), is_financial=True)
    assert ic.value is None and ic.reason == REASON_FINANCIAL
    r = roic(nopat(100.0, tax_rate=0.2), invested_capital(_ic()), is_financial=True)
    assert r.value is None and r.reason == REASON_FINANCIAL


def test_nonpositive_capital_and_sources():
    neg = invested_capital(_ic(total_equity=-500.0, short_term_borrowings=0.0))
    r = roic(nopat(10.0, tax_rate=0.2), neg)
    assert r.value is None and "≤ 0" in r.reason
    ic = invested_capital(_ic(), sources={"cash": "auto"})
    assert ic.sources["cash"] == "auto" and ic.sources["bonds"] == "user"
    n = nopat(100.0, tax_rate=0.2, sources={"operating_income": "auto"})
    assert n.sources["operating_income"] == "auto" and n.inputs["tax_rate"] == 0.2


def test_other_debt_added_but_not_counted_as_missing():
    from screener.valuation.roic import InvestedCapitalInput, invested_capital

    base = dict(total_equity=100.0, short_term_borrowings=10.0, long_term_borrowings=5.0, bonds=0.0,
                lease_liabilities=1.0, cash=20.0, short_term_investments=0.0, investments_in_associates=0.0,
                long_term_financial_assets=0.0)
    r = invested_capital(InvestedCapitalInput(**base, other_debt={"redeemable_preferred_liability": 7.0}))
    assert r.value == pytest.approx(100 + 10 + 5 + 1 + 7 - 20)
    assert r.debt["redeemable_preferred_liability"] == 7.0 and r.complete


def test_long_term_financial_assets_nonoperating_with_operating_exception():
    """장기금융자산은 비영업자산(차감). 영업 관련 확인 금액은 other_assets + operating 분류로 남긴다.
    손계산: 1000 + 500 − (180 + 70 + 100) − (60 − 10) = 1100. 영업자산으로 남긴 10은 차감하지 않는다.
    """
    x = _ic(long_term_financial_assets=50.0, other_assets={"restricted_deposits": 10.0})
    res = invested_capital(x, classification={"restricted_deposits": "operating"})
    assert res.value == pytest.approx(1100.0)
    assert res.nonoperating["long_term_financial_assets"] == 50.0
    assert res.operating_assets_kept == {"restricted_deposits": 10.0}
    assert invested_capital(_ic(long_term_financial_assets=None)).missing == ("long_term_financial_assets",)
