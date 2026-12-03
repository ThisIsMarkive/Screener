"""재무제표 수집·정규화: 연결/별도 대체, 계정 매핑, 금액 파싱, 접수일, 출처 열."""

from __future__ import annotations


import pytest

from conftest import load_fixture, stmt_row
from screener.data.account_map import load_account_map
from screener.data.dart.financials import (
    FRAME_COLUMNS,
    RawStatement,
    fetch_annual,
    filed_at_from_rcept_no,
    fiscal_period_end,
    normalize,
    parse_amount,
)

AMAP = load_account_map()


def _params(fs_div: str, year: int = 2024, corp: str = "01009789") -> dict[str, str]:
    return {"corp_code": corp, "bsns_year": str(year), "reprt_code": "11011", "fs_div": fs_div}


def _raw(rows, fs_div="CFS", year=2025, reason=None) -> RawStatement:
    return RawStatement("00000001", year, "11011", fs_div, rows[0]["rcept_no"],
                        filed_at_from_rcept_no(rows[0]["rcept_no"]), "2026-12-02T00:00:00+00:00",
                        tuple(rows), reason)


@pytest.mark.parametrize(
    "text, expected",
    [("1,234", 1234.0), ("-5", -5.0), ("(7)", -7.0), ("", None), ("-", None), (None, None), ("abc", None), (3, 3.0)],
)
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


def test_filed_at_and_period_end():
    assert filed_at_from_rcept_no("20250416000526") == "2025-04-16"
    with pytest.raises(ValueError):
        filed_at_from_rcept_no("2025ab16000526")
    with pytest.raises(ValueError):
        filed_at_from_rcept_no("20250231000001")
    assert fiscal_period_end(2025, "12") == "2025-12-31"
    assert fiscal_period_end(2024, 2) == "2024-02-29"


def test_cosmax_fixture_cfs_normalized_with_hand_checked_values(make_client, fake_dart):
    """코스맥스 2024 연결(공시 원응답 발췌) → 표준 항목. 값은 공시 금액 그대로."""
    fake_dart.add("fnlttSinglAcntAll.json", _params("CFS"), load_fixture("cosmax_2024_cfs.json"))
    raw = fetch_annual(make_client(), "01009789", 2024)
    assert raw.consolidation == "연결" and raw.fallback_reason is None
    assert raw.rcept_no == "20250416000526" and raw.filed_at == "2025-04-16"
    ns = normalize(raw, AMAP)
    assert ns.value("net_income_owner") == 85_796_823_726
    assert ns.value("equity_owner") == 473_397_931_954
    assert ns.value("equity_owner", "prior") == 362_516_945_771
    assert ns.value("revenue") == 2_166_089_636_742
    assert ns.value("noncontrolling_interests", "prior") == -3_955_506_486
    # 대차·지배+비지배 항등식(공시 금액에서 정확히 성립)
    assert ns.value("total_assets") == ns.value("total_liabilities") + ns.value("equity_total")
    assert ns.value("equity_owner") + ns.value("noncontrolling_interests") == ns.value("equity_total")
    # 총포괄손익 귀속 행(지배기업주주지분 116,615,066,204)과 섞이지 않음
    assert ns.value("net_income_owner") != 116_615_066_204
    # 고정 파일은 스크리닝 항목만 잘라 둔 것이라 투하자본용 선택 항목은 없다.
    optional = {"short_term_financial_assets", "investments_in_associates", "long_term_financial_assets"}
    assert {m.split("@")[0] for m in ns.missing} <= optional and ns.warnings == ()
    row = ns.row("net_income_owner")
    assert row["matched_by"] == "id" and row["owner_basis"] == "지배주주" and row["source"] == "dart"
    assert row["period_end"] == "2024-12-31" and row["filed_at"] == "2025-04-16"
    assert ns.row("equity_owner", "prior")["period_end"] == "2023-12-31"
    assert list(ns.frame.columns) == FRAME_COLUMNS


def test_cfs_missing_falls_back_to_ofs_and_records_it(make_client, fake_dart):
    rows = [
        stmt_row("IS", "ifrs-full_ProfitLoss", "당기순이익", "100", "80"),
        stmt_row("BS", "ifrs-full_Equity", "자본총계", "1000", "900"),
    ]
    fake_dart.add("fnlttSinglAcntAll.json", _params("OFS", 2025, "00000001"), {"status": "000", "message": "정상", "list": rows})
    raw = fetch_annual(make_client(), "00000001", 2025)
    assert raw.fs_div == "OFS" and raw.consolidation == "별도"
    assert "별도" in raw.fallback_reason
    ns = normalize(raw, AMAP)
    assert ns.value("net_income_owner") == 100 and ns.value("equity_owner") == 1000
    assert ns.row("equity_owner")["owner_basis"] == "전체"
    assert ns.row("equity_owner")["matched_by"] == "fallback:equity_total"
    assert any("별도" in w for w in ns.warnings)


def test_no_statement_returns_none(make_client):
    assert fetch_annual(make_client(), "00000009", 2025) is None


def test_name_fallback_and_is_preferred_over_cis():
    rows = [
        stmt_row("CIS", "-표준계정코드 미사용-", "당기순이익(손실)", "90", ord_=1),
        stmt_row("IS", "-표준계정코드 미사용-", "당기 순이익", "90", ord_=5),
        stmt_row("IS", "-표준계정코드 미사용-", "지배기업의 소유주에게 귀속되는 당기순이익", "70", "60"),
        stmt_row("IS", "-표준계정코드 미사용-", "비지배지분에 귀속되는 당기순이익", "20", "10"),
        stmt_row("SCE", "ifrs-full_ProfitLoss", "당기순이익", "999"),
        stmt_row("BS", "-표준계정코드 미사용-", "지배기업의 소유주에게 귀속되는 자본", "700", "650"),
    ]
    ns = normalize(_raw(rows), AMAP)
    assert ns.value("net_income") == 90
    assert ns.row("net_income")["sj_div"] == "IS"  # 표 우선순위 IS → CIS
    assert ns.row("net_income")["matched_by"] == "name"
    assert ns.value("net_income_owner") == 70
    assert ns.value("equity_owner", "prior") == 650


def test_missing_items_recorded_not_zero():
    rows = [stmt_row("IS", "ifrs-full_Revenue", "매출액", "500")]
    ns = normalize(_raw(rows), AMAP)
    assert "equity_owner@current" in ns.missing and "net_income_owner@current" in ns.missing
    assert "revenue@prior" in ns.missing  # 전기 금액 빈 값
    assert ns.value("equity_owner") is None
    assert ns.row("equity_owner") is None


def test_owner_derived_from_total_minus_nci_when_attribution_row_absent():
    rows = [
        stmt_row("BS", "ifrs-full_Equity", "자본총계", "1000"),
        stmt_row("BS", "ifrs-full_NoncontrollingInterests", "비지배지분", "100"),
        stmt_row("IS", "ifrs-full_ProfitLoss", "당기순이익", "50"),
    ]
    ns = normalize(_raw(rows), AMAP)
    assert ns.value("equity_owner") == 900
    assert ns.row("equity_owner")["matched_by"] == "derived"
    # 순이익 귀속·비지배 행이 모두 없으면 전체 값 + 경고
    assert ns.value("net_income_owner") == 50
    assert ns.row("net_income_owner")["owner_basis"] == "전체"
    assert any("net_income_owner" in w for w in ns.warnings)


def test_conflicting_duplicate_candidates_warn():
    rows = [
        stmt_row("IS", "ifrs-full_ProfitLoss", "당기순이익", "90", ord_=1),
        stmt_row("IS", "ifrs-full_ProfitLoss", "당기순이익", "95", ord_=2),
    ]
    ns = normalize(_raw(rows), AMAP)
    assert ns.value("net_income") == 90
    assert any("불일치" in w for w in ns.warnings)


def test_non_december_year_end_warns():
    ns = normalize(_raw([stmt_row("IS", "ifrs-full_Revenue", "매출액", "1")]), AMAP, acc_mt="3")
    assert ns.period_end == "2025-03-31"
    assert any("결산월" in w for w in ns.warnings)


def test_multiple_rcept_no_rejected(make_client, fake_dart):
    rows = [stmt_row("IS", "ifrs-full_Revenue", "매출액", "1", rcept_no="20260318000001"),
            stmt_row("BS", "ifrs-full_Equity", "자본총계", "1", rcept_no="20260318000002")]
    fake_dart.add("fnlttSinglAcntAll.json", _params("CFS", 2025, "00000001"), {"status": "000", "message": "정상", "list": rows})
    with pytest.raises(ValueError, match="접수번호"):
        fetch_annual(make_client(), "00000001", 2025)


def test_account_map_validation(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text("fields:\n  a:\n    statements: [XX]\n    ids: [x]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_account_map(p)
    p.write_text("fields:\n  a:\n    statements: [BS]\n    ids: [x]\n    fallback: nope\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_account_map(p)
    assert set(AMAP.required) == {"net_income_owner", "equity_owner"}
