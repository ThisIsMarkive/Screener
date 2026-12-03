"""실데이터 리포트 테스트. 네트워크 없이 합성 입력으로 검증한다."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from screener.data.dart.financials import NormalizedStatement
from screener.pipeline.sector_snapshot import group_medians
from screener.report.company import (
    CostInputs,
    build_company_analysis,
    load_company_notes,
    verify_notes,
)
from screener.report.live import build_live_context, load_screening_output
from screener.report.live_html import group_symbols, render_live_html
from screener.report.rules import load_valuation_rules
from screener.screening.classify import ScreeningConfig, classify
from screener.valuation.wacc import BetaResult

E8 = 1e8
DCF_DISCLAIMER = load_valuation_rules().dcf.disclaimer

# --- 기업 페이지 합성 입력 ------------------------------------------------------

FIN = {  # (당기, 전기), 억 원
    2024: {"revenue": (1000, 900), "operating_income": (100, 90), "pretax_income": (90, 80), "income_tax": (18, 16),
           "net_income": (62, 50), "net_income_owner": (60, 48), "total_assets": (1200, 1100),
           "equity_owner": (500, 450), "noncontrolling_interests": (20, 18), "equity_total": (520, 468),
           "total_liabilities": (680, 632), "cash": (100, 80), "short_term_financial_assets": (50, 40),
           "investments_in_associates": (10, 10), "long_term_financial_assets": (30, 25)},
    2025: {"revenue": (1100, 1000), "operating_income": (120, 100), "pretax_income": (110, 90),
           "income_tax": (22, 18), "net_income": (78, 62), "net_income_owner": (75, 60),
           "total_assets": (1300, 1200), "equity_owner": (560, 500), "noncontrolling_interests": (25, 20),
           "equity_total": (585, 520), "total_liabilities": (715, 680), "cash": (120, 100),
           "short_term_financial_assets": (60, 50), "investments_in_associates": (10, 10),
           "long_term_financial_assets": (40, 30)},
}

NOTES_YAML = """
ticker: "999990"
name: 가상화장품
fiscal_year: 2025
rcept_no: "R2025"
document_part: "R2025_00761.xml"
document_label: "FY2025 사업보고서 첨부 연결감사보고서"
items:
  short_term_borrowings: {label: 단기차입금, note: "주석 18", current: [20000000000, 3000000000],
                          prior: [18000000000, 2000000000], quote: "단기차입금 20,000,000,000 18,000,000,000 유동성장기차입금 3,000,000,000 2,000,000,000"}
  long_term_borrowings: {label: 장기차입금, note: "주석 18", current: 10000000000, prior: 11000000000,
                         quote: "장기차입금 10,000,000,000 11,000,000,000"}
  bonds: {label: 사채, note: "주석 19", current: 5000000000, prior: 5000000000, quote: "사채 합계 5,000,000,000 5,000,000,000"}
  lease_liabilities: {label: 리스부채, note: "주석 16", current: 2000000000, prior: 2500000000,
                      quote: "리스부채 합계 2,000,000,000 2,500,000,000"}
  redeemable_preferred_liability: {label: 상환전환우선주부채, note: "재무상태표", current: 0, prior: 1000000000,
                                   quote: "상환전환우선주부채 - 1,000,000,000"}
  operating_cash: {label: 사용제한 현금, note: "주석 4", current: 200000000, prior: 0,
                   absent_zero: "전기말 표에 현금 열 없음", quote: "현금 사용제한 200,000,000",
                   operating_exception: {rule: restricted_assets, account: cash}}
  operating_short_term_financial_assets: {label: 사용제한 단기금융상품, note: "주석 4", current: 300000000,
                                         operating_exception: {rule: restricted_assets,
                                                               account: short_term_financial_assets},
                                         prior: 100000000, quote: "단기금융상품 사용제한 300,000,000 100,000,000"}
  operating_long_term_financial_assets: {label: 사용제한 장기금융상품, note: "주석 4", current: 500000000,
                                        operating_exception: {rule: restricted_assets,
                                                              account: long_term_financial_assets},
                                        prior: 200000000, quote: "장기금융상품 사용제한 500,000,000 200,000,000"}
  interest_expense: {label: 이자비용, note: "현금흐름표 주석", current: 2000000000, prior: 1900000000,
                     quote: "이자비용 2,000,000,000 1,900,000,000"}
"""
DOC_TEXT = ("18. 차입금 구 분 당기말 전기말 단기차입금 20,000,000,000 18,000,000,000 유동성장기차입금 3,000,000,000 "
            "2,000,000,000 장기차입금 10,000,000,000 11,000,000,000 19. 사채 사채 합계 5,000,000,000 5,000,000,000 "
            "리스부채 합계 2,000,000,000 2,500,000,000 (4)상환전환우선주부채 - 1,000,000,000 "
            "이자비용 2,000,000,000 1,900,000,000 현금 사용제한 200,000,000 단기금융상품 사용제한 300,000,000 100,000,000 장기금융상품 사용제한 500,000,000 200,000,000")


def stmt(fy: int) -> NormalizedStatement:
    rows = [{"field": k, "period": p, "value": v[i] * E8}
            for k, v in FIN[fy].items() for i, p in enumerate(("current", "prior"))]
    return NormalizedStatement("00000000", fy, "연결", f"R{fy}", f"{fy + 1}-03-15", f"{fy}-12-31", pd.DataFrame(rows))


@pytest.fixture
def notes(tmp_path):
    (tmp_path / "999990.yaml").write_text(NOTES_YAML, encoding="utf-8")
    return load_company_notes("999990", tmp_path)


COSTS = CostInputs(0.04, "국고채 10년(테스트)", 0.08, "ERP(테스트)", 0.02, "g(테스트)", screening_r=0.12)
ROW = {"roe": 75 / ((560 + 500) / 2), "pbr": 2.0, "per": 1120 / 75, "market_cap": 1120 * E8, "price": 10_000,
       "price_date": "2026-12-02", "price_source": "fdr:naver", "shares_common": 1120 * E8 / 10_000,
       "shares_preferred": 0, "shares_report": "3분기보고서", "shares_as_of": "2026-09-30", "group": "ODM·OEM"}


def beta(b: float, r2: float, se: float) -> BetaResult:
    return BetaResult(b, 0.0, r2, se, 104, "W", pd.Timestamp("2024-12-01"), pd.Timestamp("2026-12-02"))


def analysis(notes, b=beta(0.9, 0.35, 0.1), rules=None):
    return build_company_analysis(
        statements={2024: stmt(2024), 2025: stmt(2025)}, snapshot_row=ROW, notes=notes,
        notes_checks=verify_notes(notes, DOC_TEXT), beta=b, beta_source="주간 수익률 104개(테스트)", costs=COSTS,
        rules=rules,
    )


def rules_with(tmp_path, edit):
    """config/valuation.yaml을 고쳐 쓴 규칙(회사 값이 아니라 규칙 파일이 계산을 정하는지 확인용)."""
    from screener.report.rules import VALUATION_RULES_PATH

    raw = yaml.safe_load(VALUATION_RULES_PATH.read_text(encoding="utf-8"))
    edit(raw)
    path = tmp_path / "valuation.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return load_valuation_rules(path)


def test_verify_notes_matches_source_and_flags_mismatch(notes):
    assert all(c.status == "통과" for c in verify_notes(notes, DOC_TEXT))
    bad = verify_notes(notes, DOC_TEXT.replace("10,000,000,000 11,000", "10,000,000,001 11,000"))
    assert [c.status for c in bad if "장기차입금" in c.name] == ["실패"]
    assert [c.status for c in verify_notes(notes, None)] == ["실패"]
    cash = next(c for c in verify_notes(notes, DOC_TEXT) if "사용제한 현금" in c.name)
    assert cash.status == "통과" and "전기말 표에 현금 열 없음" in cash.reason  # 칸이 없는 0원은 사유로 기록


def test_company_values_hand_checked(notes):
    a = analysis(notes)
    r, g = 0.12, 0.02
    assert a.justified_pbr == pytest.approx((a.roe - g) / (r - g))
    assert a.implied_roe == pytest.approx(g + 2.0 * (r - g))
    # 투하자본 = 자본총계 + 이자부부채 − (현금·관계기업·단기/장기금융자산 중 사용제한 제외분)
    assert a.ic_end.value == pytest.approx((585 + 230 + 100 + 50 + 20 + 0 - (120 - 2) - (60 - 3) - 10 - (40 - 5)) * E8)
    assert a.ic_begin.value == pytest.approx((520 + 200 + 110 + 50 + 25 + 10 - 100 - (50 - 1) - 10 - (30 - 2)) * E8)
    assert a.ic_end.complete and a.ic_begin.complete
    assert a.ic_end.operating_assets_kept == {"operating_cash": pytest.approx(2 * E8),
                                              "operating_short_term_financial_assets": pytest.approx(3 * E8),
                                              "operating_long_term_financial_assets": pytest.approx(5 * E8)}
    assert a.nopat.value == pytest.approx(120 * E8 * (1 - 0.2))  # 유효세율 22/110
    assert a.roic.value == pytest.approx(96 / ((765 + 728) / 2))
    assert a.cost_of_debt_pretax == pytest.approx(20 / ((400 + 395) / 2))
    assert a.dupont_years[2025].roe == pytest.approx(a.roe)
    assert a.headline.startswith("가상화장품: PBR 2.00배")


def test_dcf_default_assumptions_and_identity(notes):
    a = analysis(notes)
    x = a.dcf.inputs
    assert list(x.revenue_growth) == [0.02] * 5
    assert x.operating_margin[0] == pytest.approx(120 / 1100)
    assert x.reinvestment[0] == pytest.approx(1100 / 765)  # 매출 ÷ 기말 투하자본
    assert x.ronic == pytest.approx(a.wacc.value)
    assert a.dcf.enterprise_value == pytest.approx(a.dcf.enterprise_value_ep, rel=1e-8)
    assert x.net_debt == pytest.approx(400 * E8) and x.nonoperating_assets == pytest.approx((190 - 2 - 3 + 35) * E8)
    assert DCF_DISCLAIMER in a.provenance["dcf"]
    # 민감도: 칸마다 RONIC = WACC → 잔존 성장은 가치를 거의 바꾸지 않는다
    row = a.dcf_sensitivity.values.iloc[2]
    assert row.max() / row.min() - 1 < 0.05
    assert {c.name: c.status for c in a.checks}["DCF = EP 기업가치"] == "통과"


def test_beta_quality_rule(notes):
    good = analysis(notes, beta(0.9, 0.35, 0.1))
    assert good.beta_used == pytest.approx(0.9)
    assert good.wacc.cost_of_equity == pytest.approx(0.04 + 0.9 * 0.08)
    poor = analysis(notes, beta(0.13, 0.007, 0.15))
    assert poor.beta_used == 1.0 and "미달" in poor.beta_note
    assert poor.wacc.cost_of_equity == pytest.approx(0.12)
    assert {c.name: c.status for c in poor.checks}["개별 베타 회귀 품질"] == "경고"


def test_rules_file_drives_beta_assets_and_dcf(notes, tmp_path):
    """베타 기준·자산 분류·예외 대상·DCF 기간을 규칙 파일만 바꿔 바꿀 수 있다."""
    def loosen(raw):
        raw["beta"]["min_r_squared"] = 0.001
        raw["beta"]["min_t"] = 0.5
    assert analysis(notes, beta(0.13, 0.007, 0.15), rules_with(tmp_path, loosen)).beta_used == pytest.approx(0.13)

    def ltfa_operating(raw):  # 장기금융자산을 영업자산으로 두면 예외 규칙 대상에서도 빠져야 한다
        raw["invested_capital"]["assets"]["long_term_financial_assets"]["classification"] = "operating"
        raw["invested_capital"]["operating_exceptions"]["restricted_assets"]["applies_to"] = [
            "short_term_financial_assets"]
    with pytest.raises(ValueError, match="규칙"):  # 회사 입력이 규칙에 없는 계정을 예외로 표시
        analysis(notes, rules=rules_with(tmp_path, ltfa_operating))

    def horizon(raw):
        raw["dcf"]["horizon_years"] = 7
    assert len(analysis(notes, rules=rules_with(tmp_path, horizon)).dcf.inputs.revenue_growth) == 7


@pytest.mark.parametrize("edit, msg", [
    (lambda r: r["dcf"].__setitem__("revenue_growth", "consensus"), "지원하지 않음"),
    (lambda r: r["forecast_tax"].__setitem__("rate", 0.264), "법정세율"),
    (lambda r: r["invested_capital"]["assets"].pop("cash"), "분류가 없는"),
    (lambda r: r["invested_capital"]["operating_exceptions"]["restricted_assets"]
     .__setitem__("applies_to", ["equity"]), "비영업자산 계정"),
    (lambda r: r["beta"].__setitem__("frequency", "D"), "frequency"),
])
def test_rules_file_validated(tmp_path, edit, msg):
    with pytest.raises(ValueError, match=msg):
        rules_with(tmp_path, edit)


def test_group_symbols_follow_universe_order_not_names():
    s = group_symbols(("가그룹", "나그룹", "미분류"))
    assert s["가그룹"][0] == "circle" and s["나그룹"][0] == "square" and s["미분류"][0] == "triangle-up"


def test_no_company_names_or_tickers_in_source():
    """회사 이름·종목코드·고유번호는 설정 파일에만 있다(코드는 일반 규칙만)."""
    from screener.screening.universe import load_universe

    root = Path(__file__).resolve().parents[2] / "src" / "screener"
    uni = load_universe("cosmetics")
    needles = {m.name for m in uni.members} | {m.ticker for m in uni.members} | {m.corp_code for m in uni.members}
    needles |= {e.name for e in uni.excluded}
    hits = []
    for py in root.rglob("*.py"):
        if py.name == "sample.py":
            continue
        text = py.read_text(encoding="utf-8")
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        code = re.sub(r'"""[\s\S]*?"""', "", code)  # docstring의 예시는 허용
        hits += [f"{py.name}:{n}" for n in needles if n in code]
    assert hits == []


def test_every_company_number_has_provenance(notes):
    p = analysis(notes).provenance
    for key in ("price", "market_cap", "roe_pbr", "justified", "five_year", "dupont", "nopat", "invested_capital",
                "beta", "wacc", "dcf", "shares"):
        assert p[key], key
    assert "R2025" in p["roe_pbr"] and "2026-12-02" in p["price"] and "국고채 10년(테스트)" in p["wacc"]


# --- 업종 화면 합성 산출물 ------------------------------------------------------

FIRMS = [  # ticker, name, group, roe, pbr, per, flags
    ("000010", "가브랜드", "브랜드사", 0.04, 0.5, 12.0, ""),
    ("000020", "나브랜드", "브랜드사", 0.15, 2.5, 18.0, ""),
    ("000030", "다ODM", "ODM·OEM", 0.20, 3.0, 15.0, ""),
    ("000040", "라ODM", "ODM·OEM", 0.06, 0.7, 11.0, ""),
    ("000050", "마생활", "브랜드사", 0.03, 0.6, 20.0, "예외 포함"),
    ("000060", "바혼합", "미분류", -0.05, 1.2, float("nan"), "수기 확인 필요"),
    ("000070", "사소재", "B2B 소재", 0.08, 1.5, 19.0, ""),
]


def write_screening_output(d: Path, tamper: bool = False) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    uni = d / "u.yaml"
    uni.write_text(yaml.safe_dump({
        "label": "화장품", "groups": ["브랜드사", "ODM·OEM", "B2B 소재", "미분류"],
        "members": [{"ticker": t, "name": n, "corp_code": f"0000{t[-4:]}", "induty_code": "20423", "group": g}
                    for t, n, g, *_ in FIRMS],
        "excluded": [{"ticker": "000099", "name": "지주", "reason": "지주회사"}],
    }, allow_unicode=True), encoding="utf-8")
    df = pd.DataFrame(FIRMS, columns=["ticker", "name", "group", "roe", "pbr", "per", "universe_flags"])
    df["sector"] = "화장품"
    df["flags"] = ""
    res = classify(df[["ticker", "name", "sector", "roe", "pbr", "per", "flags"]], r=0.12, g=0.02,
                   config=ScreeningConfig(min_peers=3))
    t = res.table.merge(df[["ticker", "group", "universe_flags"]], on="ticker")
    if tamper:
        t.loc[t["ticker"] == "000010", "verdict"] = "후보"
    t.to_csv(d / "screening.csv", index=False)
    group_medians(t).to_csv(d / "group_medians.csv", index=False)
    pd.DataFrame([["대상", "점검", "통과", "정상"]], columns=["category", "name", "status", "reason"]).to_csv(
        d / "checks.csv", index=False)
    (d / "assumptions.yaml").write_text(yaml.safe_dump({
        "universe": str(uni), "sector": "화장품", "fiscal_year": 2025, "as_of": "2026-12-02",
        "basis_period": "FY2025 연간(사업보고서, 연결 우선)", "universe_decided_at": "2026-12-03",
        "cost_of_equity": {"r": 0.12, "risk_free": {"value": 0.04, "source_name": "국고채 10년(테스트)",
                                                   "as_of": "2026-12-02"},
                           "equity_risk_premium": {"value": 0.08, "source_name": "ERP(테스트)", "as_of": "2026-06-30"}},
        "g": {"value": 0.02, "source_name": "g(테스트)", "as_of": "2026-12-03"},
        "thresholds": {"candidate_ratio": 0.6, "justified_ratio": 0.8, "min_peers": 3},
    }, allow_unicode=True), encoding="utf-8")
    return d


@pytest.fixture
def live_ctx(tmp_path, notes):
    out = load_screening_output(write_screening_output(tmp_path / "scr"))
    return build_live_context(out, company=analysis(notes))


def test_verdicts_and_headline_match_csv(live_ctx):
    csv = pd.read_csv(Path(live_ctx.screening_dir) / "screening.csv", dtype={"ticker": str})
    assert dict(live_ctx.screening.counts()) == csv["verdict"].value_counts().to_dict()
    checks = {c.name: c for c in live_ctx.checks}
    assert checks["판정 재현(스크리닝 CSV)"].status == "통과"
    assert checks["그룹별 중앙값 재현"].status == "통과"
    page = render_live_html(live_ctx, plotly_js="cdn")
    assert live_ctx.headline_screen in page and live_ctx.company.headline in page
    for n, v in live_ctx.screening.counts().items():
        assert v == int((csv["verdict"] == n).sum())


def test_tampered_csv_fails_reproduction(tmp_path):
    out = load_screening_output(write_screening_output(tmp_path / "bad", tamper=True))
    ctx = build_live_context(out)
    assert {c.name: c.status for c in ctx.checks}["판정 재현(스크리닝 CSV)"] == "실패"
    assert '<span class="tag t-f">실패</span>' in render_live_html(ctx, plotly_js="cdn")


def test_flags_groups_and_grid_shown(live_ctx):
    page = render_live_html(live_ctx, plotly_js="cdn")
    assert "예외 포함" in page and "수기 확인 필요" in page and "미분류" in page
    assert "미분류 1개사는 그룹 중앙값에서 빼고" in page
    assert "미분류" not in set(live_ctx.group_medians["group"])
    cur = live_ctx.verdict_grid.at[0.12, 0.02]
    assert cur == dict(live_ctx.screening.counts())
    assert 'class="n cur"' in page
    assert "지주회사" in page  # 대상에서 뺀 회사


def test_company_page_disclaimer_sources_and_empty_thesis(live_ctx):
    page = render_live_html(live_ctx, plotly_js="cdn")
    assert page.count(DCF_DISCLAIMER) >= 2
    assert "투자 논제는 추후 기업 분석 리포트에서 작성합니다" in page
    assert len(re.findall(r'class="src"', page)) >= 12  # 카드마다 출처 줄
    statuses = {r["item"]: r["status"] for r in live_ctx.data_sources}
    assert statuses["재무제표"] == "연결" and statuses["주가·시가총액"] == "연결"
    assert statuses["무위험금리"].startswith("수기 입력") and statuses["주식위험프리미엄"].startswith("수기 입력")
    assert "미연결(예시 데이터)" not in page
    assert "data/private" not in page.replace("사용자 입력(data/private)", "")  # 컨센서스 값 없음


def test_cli_live_mode_without_company(tmp_path):
    from screener.report.__main__ import main

    d = write_screening_output(tmp_path / "scr")
    out, figs = tmp_path / "r.html", tmp_path / "figs"
    assert main(["--screening-dir", str(d), "--company", "none", "--out", str(out), "--figures", str(figs),
                 "--plotly-js", "cdn"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "① 업종 스크리닝" in text and "② 기업 페이지" not in text
    assert [p.name for p in figs.glob("*.png")] == ["screening_scatter.png"]


@pytest.mark.live
def test_live_report_from_project_config(tmp_path):
    """실제 스크리닝 산출물·DART 캐시로 생성(캐시·키 필요)."""
    from screener.report.__main__ import main
    from screener.report.live import load_report_config

    cfg = load_report_config()
    if not Path(cfg["screening_dir"]).exists():
        pytest.skip("스크리닝 산출물 없음")
    out = tmp_path / "live.html"
    assert main(["--out", str(out), "--no-figures", "--plotly-js", "cdn"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "코스맥스" in text and DCF_DISCLAIMER in text


def test_breakeven_r_is_where_first_candidate_appears(tmp_path):
    """표시 전용: 판정 규칙은 그대로, r만 낮춰 첫 후보가 나오는 경계를 엔진 판정으로 확인한다."""
    from screener.report.live import breakeven_r, reclassify

    out = load_screening_output(write_screening_output(tmp_path / "scr"))
    be = breakeven_r(out)
    assert reclassify(out).counts().get("후보", 0) == 0 and be.r is not None
    # 손계산: r_i = g + 0.6 × (ROE − g) / PBR 중 최댓값(중앙값 미만·ROE > g인 회사)
    t = reclassify(out).table
    pool = t[t["below_median"] & (t["roe"] > 0.02)]
    assert be.r == pytest.approx((0.02 + 0.6 * (pool["roe"] - 0.02) / pool["pbr"]).max())
    below = reclassify(out, be.r - 1e-6, 0.02).table.set_index("ticker")["verdict"]
    above = reclassify(out, be.r + 1e-6, 0.02).table.set_index("ticker")["verdict"]
    assert all(below[tk] == "후보" for tk in be.tickers) and (above == "후보").sum() == 0
    ctx = build_live_context(out)
    assert be.sentence() in render_live_html(ctx, plotly_js="cdn")
    assert ctx.screening.counts().get("후보", 0) == 0  # 판정은 그대로


def test_breakeven_r_none_when_candidates_exist(tmp_path):
    from screener.report.live import breakeven_r

    d = write_screening_output(tmp_path / "scr")
    a = yaml.safe_load((d / "assumptions.yaml").read_text(encoding="utf-8"))
    a["cost_of_equity"]["r"] = 0.03  # 낮은 r: 이미 후보가 있음
    (d / "assumptions.yaml").write_text(yaml.safe_dump(a, allow_unicode=True), encoding="utf-8")
    be = breakeven_r(load_screening_output(d))
    assert be.r is None and "이미 후보" in be.reason
