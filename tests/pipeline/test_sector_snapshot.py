"""스냅샷 → 지표 손계산 → 판정·그룹별 중앙값 엔드투엔드(가짜 DART·가짜 시세)."""

from __future__ import annotations

import math
from datetime import date

import pytest

from conftest import stmt_row
from screener.collect import main as collect_main
from screener.data.dart.shares import ShareCount
from screener.data.prices.fdr import PricePoint, manual_price
from screener.pipeline.sector_snapshot import (
    Assumption,
    CostOfEquity,
    build_snapshot,
    compute_metrics,
    group_medians,
    market_cap_from,
    run_screening,
)
from screener.screening.universe import load_universe

EOK = 1e8
AS_OF = date(2026, 12, 2)

UNIVERSE = """
label: 화장품
rule: 테스트
induty_codes: ["20423"]
groups: [브랜드, ODM]
members:
  - {ticker: "000010", name: 가브랜드, corp_code: "00000010", induty_code: "20423", group: 브랜드}
  - {ticker: "000020", name: 나ODM, corp_code: "00000020", induty_code: "20423", group: ODM, preferred_tickers: ["000025"]}
  - {ticker: "000030", name: 다적자, corp_code: "00000030", induty_code: "20423", group: 브랜드}
  - {ticker: "000040", name: 라결측, corp_code: "00000040", induty_code: "20423", group: ODM}
"""

# corp: (지배순이익, 기초 지배자본, 기말 지배자본, 보통주, 우선주, 종가)  — 금액 억 원
FIRMS = {
    "00000010": (100, 900, 1100, 10_000_000, 0, 5_500),
    "00000020": (50, 500, 500, 1_000_000, 100_000, 20_000),
    "00000030": (-10, 200, 200, 1_000_000, 0, 1_000),
}
PRICES = {"000010": 5_500, "000020": 20_000, "000025": 10_000, "000030": 1_000}


def _statement(ni, eq_b, eq_e):
    w = lambda x: str(int(x * EOK))  # noqa: E731
    return [
        stmt_row("IS", "ifrs-full_ProfitLossAttributableToOwnersOfParent", "지배기업의 소유주에게 귀속되는 당기순이익", w(ni), w(ni * 0.9)),
        stmt_row("IS", "ifrs-full_ProfitLoss", "당기순이익", w(ni), w(ni * 0.9)),
        stmt_row("BS", "ifrs-full_EquityAttributableToOwnersOfParent", "지배기업의 소유주에게 귀속되는 지분", w(eq_e), w(eq_b)),
        stmt_row("BS", "ifrs-full_NoncontrollingInterests", "비지배지분", "0", "0"),
        stmt_row("BS", "ifrs-full_Equity", "자본총계", w(eq_e), w(eq_b)),
        stmt_row("BS", "ifrs-full_Liabilities", "부채총계", w(300), w(300)),
        stmt_row("BS", "ifrs-full_Assets", "자산총계", w(eq_e + 300), w(eq_b + 300)),
    ]


@pytest.fixture
def setup(tmp_path, fake_dart, make_client):
    p = tmp_path / "u.yaml"
    p.write_text(UNIVERSE, encoding="utf-8")
    for corp, (ni, eb, ee, common, pref, _) in FIRMS.items():
        fake_dart.add("company.json", {"corp_code": corp}, {"status": "000", "message": "정상", "acc_mt": "12", "induty_code": "20423"})
        fake_dart.add("fnlttSinglAcntAll.json",
                      {"corp_code": corp, "bsns_year": "2025", "reprt_code": "11011", "fs_div": "CFS"},
                      {"status": "000", "message": "정상", "list": _statement(ni, eb, ee)})
        rows = [{"rcept_no": "20261116000001", "se": "보통주", "istc_totqy": str(common), "tesstk_co": "0", "stlm_dt": "2026-09-30"}]
        if pref:
            rows.append({"rcept_no": "20261116000001", "se": "우선주", "istc_totqy": str(pref), "tesstk_co": "0", "stlm_dt": "2026-09-30"})
        fake_dart.add("stockTotqySttus.json", {"corp_code": corp, "bsns_year": "2026", "reprt_code": "11014"},
                      {"status": "000", "message": "정상", "list": rows})

    def price_fn(ticker, as_of):
        return PricePoint(ticker, PRICES[ticker], "2026-12-02", as_of.isoformat(), "fdr:naver", "t")

    return load_universe(p), make_client(), price_fn


def test_compute_metrics_hand_calc():
    m = compute_metrics(100, 900, 1100, 550)
    assert m["roe"] == pytest.approx(0.10) and m["roe_basis"] == "평균"
    assert m["pbr"] == pytest.approx(0.5) and m["per"] == pytest.approx(5.5)
    m = compute_metrics(-10, 200, 200, 10)
    assert m["roe"] == pytest.approx(-0.05) and math.isnan(m["per"])
    m = compute_metrics(10, None, 100, 50)
    assert m["roe_basis"] == "기말" and m["notes"]
    m = compute_metrics(60, 24, 188, 332)  # 상장 증자로 자본 급증(진코스텍 FY2025 유형)
    assert m["roe"] == pytest.approx(60 / 106) and any("자본" in n and "왜곡" in n for n in m["notes"])
    m = compute_metrics(10, 100, -5, 50)
    assert math.isnan(m["roe"]) and math.isnan(m["pbr"])


def test_market_cap_preferred_handling():
    sc = ShareCount(1_000, 100, 1_000, 0, 100, 0, "2026-09-30", "r", "20261116000001", "2026-11-16", "t")
    common = manual_price("a", 10, AS_OF, AS_OF)
    pref = manual_price("b", 5, AS_OF, AS_OF)
    assert market_cap_from(sc, common, [pref]) == (10_500, [])
    cap, notes = market_cap_from(sc, common, [])
    assert cap == 10_000 and "종류주" in notes[0]


def test_snapshot_end_to_end(setup):
    uni, client, price_fn = setup
    snap = build_snapshot(uni, 2025, AS_OF, client, price_fn=price_fn)
    t = snap.table.set_index("ticker")
    a, b, c, d = (t.loc[x] for x in ("000010", "000020", "000030", "000040"))
    assert a["roe"] == pytest.approx(100 / 1000) and a["pbr"] == pytest.approx(550 / 1100) and a["per"] == pytest.approx(5.5)
    assert b["market_cap"] == pytest.approx(200 * EOK + 10 * EOK)  # 보통주 + 우선주
    assert b["pbr"] == pytest.approx(210 / 500)
    assert c["roe"] == pytest.approx(-0.05) and math.isnan(c["per"])
    assert d["not_computable"] and "사업보고서" in d["issues"]
    # 출처 열
    assert a["consolidation"] == "연결" and a["filed_at"] == "2026-03-18" and a["period_end"] == "2025-12-31"
    assert a["price_source"] == "fdr:naver" and a["shares_report"] == "2026 3분기보고서"
    statuses = {ch.name: ch.status for ch in snap.checks}
    assert statuses["가브랜드(000010)"] == "통과" and statuses["라결측(000040)"] == "실패"
    assert snap.meta["basis_period"].startswith("FY2025 연간")
    assert set(snap.financials["ticker"]) == {"000010", "000020", "000030"}


def test_screening_and_group_medians(setup):
    uni, client, price_fn = setup
    snap = build_snapshot(uni, 2025, AS_OF, client, price_fn=price_fn)
    coe = CostOfEquity(Assumption(0.03, "국고채 10년 수기", "2026-12-01"), Assumption(0.06, "사용자 가정", "2026-12-02"))
    assert coe.r == pytest.approx(0.09) and coe.as_dict()["risk_free"]["source"] == "user"
    result, groups = run_screening(snap, coe, Assumption(0.02, "사용자 가정", "2026-12-02"))
    v = result.table.set_index("ticker")["verdict"]
    assert v["000030"] == "판정 불가(적자)" and v["000040"] == "판정 불가"
    assert v["000010"] == "중앙값 이상"  # PBR 0.5 ≥ 중앙 0.42
    assert result.r == pytest.approx(0.09)
    grp = result.peer_groups["전체"]
    assert grp.n == 3 and grp.fallback_used  # 유효 3개 < min_peers 15 → 대체 경로 기록
    g = groups.set_index("group")
    assert g.loc["브랜드", "median_pbr"] == pytest.approx((0.5 + 0.05) / 2)
    assert g.loc["ODM", "n_members"] == 2 and g.loc["ODM", "n_valid"] == 1
    assert g.loc["ODM", "median_roe"] == pytest.approx(0.10)
    assert g.loc["전체", "median_pbr"] == pytest.approx(0.42)
    assert g.loc["전체", "median_per"] == pytest.approx((5.5 + 4.2) / 2)  # 적자 PER 제외
    assert "issues" in result.table.columns


def test_group_medians_without_verdict():
    import pandas as pd

    df = pd.DataFrame({"group": ["브랜드", "ODM"], "roe": [0.1, float("nan")], "pbr": [1.0, 2.0], "per": [10.0, -1.0]})
    g = group_medians(df).set_index("group")
    assert g.loc["ODM", "n_valid"] == 0 and g.loc["전체", "median_pbr"] == 1.0


def test_cli_screen_writes_outputs(setup, tmp_path, monkeypatch, fake_dart):
    uni, client, price_fn = setup
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("screener.collect.DartClient", lambda **kw: client)
    monkeypatch.setattr("screener.pipeline.sector_snapshot.fetch_close", price_fn)
    import screener.collect as col
    monkeypatch.setattr(col, "build_snapshot",
                        lambda *a, **k: build_snapshot(*a, **{**k, "price_fn": price_fn}))
    rc = collect_main([
        "screen", "--universe", str(tmp_path / "u.yaml"), "--fy", "2025", "--as-of", "2026-12-02",
        "--rf", "0.03", "--rf-source", "국고채 10년 수기", "--rf-date", "2026-12-01",
        "--erp", "0.06", "--erp-source", "사용자 가정", "--erp-date", "2026-12-02", "--g", "0.02",
    ])
    assert rc == 0
    out = tmp_path / "output" / "screening" / "u_2026-12-02"
    for f in ("screening.csv", "group_medians.csv", "checks.csv", "assumptions.yaml"):
        assert (out / f).exists()
    import yaml

    a = yaml.safe_load((out / "assumptions.yaml").read_text(encoding="utf-8"))
    assert a["basis_period"].startswith("FY2025") and a["cost_of_equity"]["r"] == pytest.approx(0.09)
    assert a["cost_of_equity"]["risk_free"] == {"value": 0.03, "source_name": "국고채 10년 수기", "as_of": "2026-12-01", "source": "user", "provisional": False}
    assert (tmp_path / "data" / "cache" / "snapshots" / "2026-12-02" / "u_fy2025_snapshot.csv").exists()


def test_provisional_rf_label_and_gap():
    rf = Assumption(0.03981, "국고채 10년(재경일보 인용)", "2026-11-16", provisional=True)
    assert "임시값" in rf.label() and "3.98%" in rf.label()
    assert rf.gap_days(AS_OF) == 16
    assert CostOfEquity(rf, Assumption(0.082, "한국공인회계사회 설문", "2026-06-30")).r == pytest.approx(0.12181)


def test_verdict_shift_counts_and_changes(setup):
    from screener.pipeline.sector_snapshot import verdict_shift

    uni, client, price_fn = setup
    snap = build_snapshot(uni, 2025, AS_OF, client, price_fn=price_fn)
    g = Assumption(0.02, "가정", "2026-12-02")
    hi, _ = run_screening(snap, CostOfEquity(Assumption(0.04, "a", "2026-12-02"), Assumption(0.08, "b", "2026-12-02")), g)
    lo, _ = run_screening(snap, CostOfEquity(Assumption(0.09, "a", "2026-12-02"), Assumption(0.0, "b", "2026-12-02"), beta=0.0), g)
    shift = verdict_shift(hi, lo)
    counts = shift.attrs["counts"]
    assert counts["base"].sum() == counts["other"].sum() == 4
    assert shift.attrs["r_base"] == pytest.approx(0.12) and shift.attrs["r_other"] == pytest.approx(0.09)
    assert list(shift.columns) == ["ticker", "name", "kind", "verdict_base", "verdict_other", "reason_base", "reason_other"]
    assert set(shift["kind"]) <= {"판정", "사유"}
    same, _ = run_screening(snap, CostOfEquity(Assumption(0.04, "a", "x"), Assumption(0.08, "b", "x")), g)
    assert verdict_shift(hi, same).empty


def test_snapshot_carries_universe_flags(setup, tmp_path):
    uni, client, price_fn = setup
    from dataclasses import replace

    flagged = replace(uni, members=(replace(uni.members[0], flags=("예외 포함",), cosmetics_share=0.37),) + uni.members[1:])
    snap = build_snapshot(flagged, 2025, AS_OF, client, price_fn=price_fn)
    row = snap.table.set_index("ticker").loc["000010"]
    assert row["universe_flags"] == "예외 포함" and row["cosmetics_share"] == pytest.approx(0.37)
    result, _ = run_screening(snap, CostOfEquity(Assumption(0.03, "a", "x"), Assumption(0.06, "b", "x")), Assumption(0.02, "g", "x"))
    assert result.table.set_index("ticker").loc["000010", "universe_flags"] == "예외 포함"


def test_group_medians_skips_unclassified_but_keeps_it_in_total():
    import pandas as pd

    df = pd.DataFrame({
        "group": ["브랜드사", "브랜드사", "미분류"],
        "roe": [0.10, 0.20, 0.30], "pbr": [1.0, 2.0, 9.0], "per": [10.0, 10.0, 30.0],
    })
    g = group_medians(df)
    assert "미분류" not in set(g["group"])
    t = g.set_index("group")
    assert t.loc["브랜드사", "median_pbr"] == pytest.approx(1.5)
    assert t.loc["전체", "n_members"] == 3 and t.loc["전체", "median_pbr"] == pytest.approx(2.0)
    assert g.attrs["skipped"] == {"미분류": 1}
