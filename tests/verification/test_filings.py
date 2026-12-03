"""공시 원문 대조 테스트. 합성 사업보고서 XML로 검증한다."""

from __future__ import annotations

import pytest

from screener.verification.filings import compare, parse_amount, read_filing_values, statement_tables


def _table(title: str, unit: str, rows: list[tuple[str, ...]]) -> str:
    body = "".join("<TR>" + "".join(f"<TD>{c}</TD>" for c in r) + "</TR>" for r in rows)
    return (f"<TITLE>{title}</TITLE><P>(단위 : {unit})</P><TABLE><TR><TH>과목</TH><TH>제 10 기</TH><TH>제 9 기</TH></TR>"
            f"{body}</TABLE>")


def _doc(consolidated: bool, unit: str = "원") -> str:
    p = "연결 " if consolidated else ""
    bs = [("자산총계", "1,000", "900"), ("지배기업의 소유주에게 귀속되는 자본", "400", "350"),
          ("비지배지분", "20", "18"), ("자본총계", "420", "368")]
    is_ = [("매출액 (주7,37)", "500", "450"), ("매출원가", "(300)", "(280)"), ("영업손익", "60", "50"),
           ("당기순이익", "40", "30"), ("비지배지분", "5", "4"), ("지배기업소유주지분 (주35)", "35", "26"),
           ("총포괄이익", "50", "33"), ("지배기업소유주지분", "45", "29")]
    if not consolidated:
        bs = [r for r in bs if "지배" not in r[0]]
        is_ = [r for r in is_ if "지배" not in r[0]]
    return ("<TITLE>III. 재무에 관한 사항</TITLE>"
            + _table(f"2-1. {p}재무상태표" if consolidated else "4-1. 재무상태표", unit, bs)
            + _table(f"2-2. {p}포괄손익계산서" if consolidated else "4-2. 포괄손익계산서", unit, is_)
            + "<TITLE>3. 연결재무제표 주석</TITLE><P>자산총계 | 1</P>")


def test_parse_amount_signs_and_dash():
    assert parse_amount("(1,234)") == -1234 and parse_amount("-1,234") == -1234
    assert parse_amount("-") == 0 and parse_amount("5,7,8") == 578 and parse_amount("주7") is None


def test_consolidated_reads_owner_rows_after_net_income_and_prior_column():
    t = statement_tables(_doc(True, "백만원"), consolidated=True)
    assert t["bs"].unit == 1e6 and "연결" in t["is"].title
    v = read_filing_values(t, consolidated=True)
    assert v["revenue"].value == 500e6  # '(주7,37)' 주석 참조를 떼고 매출액으로 인식
    assert v["operating_income"].value == 60e6  # '영업손익'도 영업이익
    assert v["net_income_owner"].value == 35e6  # 당기순이익 아래 첫 지배 행(총포괄이익 귀속 45가 아님)
    assert v["equity_owner"].value == 400e6 and v["equity_owner_prior"].value == 350e6
    assert v["total_assets"].value == 1000e6


def test_separate_statements_use_totals():
    v = read_filing_values(statement_tables(_doc(False), consolidated=False), consolidated=False)
    assert v["net_income_owner"].value == 40 and v["equity_owner"].value == 420


def test_compare_tolerates_unit_rounding_only():
    v = read_filing_values(statement_tables(_doc(True, "백만원"), True), True)["revenue"]
    assert compare(500_400_000, v, 1e6)[0] == "일치"
    status, note = compare(501_000_000, v, 1e6)
    assert status == "불일치" and "+0.20%" in note
    assert compare(None, v, 1e6)[0] == "수집값 없음"


@pytest.mark.live
def test_live_five_companies_match_filings():
    """실제 사업보고서와 대조(DART 캐시·키 필요)."""
    from pathlib import Path

    import yaml

    from screener.verification.__main__ import CONFIG, run

    cfg = yaml.safe_load(Path(CONFIG).read_text(encoding="utf-8"))
    checks = run(cfg)
    assert len(checks) == 30 and all(c.status == "일치" for c in checks)
