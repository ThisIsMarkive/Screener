"""주식 수(보통주·종류주, 기준일 이전 최신 보고서)와 종가(휴일·수기·캐시)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from screener.data.dart.shares import latest_share_count, parse_share_rows
from screener.data.prices.fdr import fetch_close, manual_price


def share_rows(rcept_no: str, stlm_dt: str, common=("58,492,759", "89,168"), pref=("10,557,830", "701")):
    rows = [{"rcept_no": rcept_no, "se": "보통주", "istc_totqy": common[0], "tesstk_co": common[1], "stlm_dt": stlm_dt}]
    if pref:
        rows.append({"rcept_no": rcept_no, "se": "종류주", "istc_totqy": pref[0], "tesstk_co": pref[1], "stlm_dt": stlm_dt})
    rows.append({"rcept_no": rcept_no, "se": "합계", "istc_totqy": "-", "tesstk_co": "-", "stlm_dt": stlm_dt})
    return rows


def test_parse_share_rows_amorepacific_q3_2026():
    """아모레퍼시픽 2026 3분기 보고서 주식총수 현황(공시 값)."""
    sc = parse_share_rows(share_rows("20261116001414", "2026-09-30"), "2026 3분기보고서", "t")
    assert sc.common_outstanding == 58_492_759 - 89_168 == 58_403_591
    assert sc.preferred_outstanding == 10_557_830 - 701
    assert sc.filed_at == "2026-11-16" and sc.as_of == "2026-09-30"


def test_parse_share_rows_without_common_raises():
    with pytest.raises(ValueError):
        parse_share_rows([{"rcept_no": "20260101000001", "se": "합계", "istc_totqy": "1"}], "x", "t")


def test_latest_share_count_picks_most_recent_report_filed_before_as_of(make_client, fake_dart):
    corp = "00583424"
    q3 = {"corp_code": corp, "bsns_year": "2026", "reprt_code": "11014"}
    h1 = {"corp_code": corp, "bsns_year": "2026", "reprt_code": "11012"}
    fake_dart.add("stockTotqySttus.json", q3, {"status": "000", "message": "정상", "list": share_rows("20261116001414", "2026-09-30")})
    fake_dart.add("stockTotqySttus.json", h1, {"status": "000", "message": "정상",
                                               "list": share_rows("20260814000001", "2026-06-30", common=("100", "0"), pref=None)})
    c = make_client()
    assert latest_share_count(c, corp, date(2026, 12, 2)).report == "2026 3분기보고서"
    # 3분기 보고서 접수(11-16) 전 기준일이면 반기보고서
    sc = latest_share_count(c, corp, date(2026, 11, 10))
    assert sc.report == "2026 반기보고서" and sc.common_outstanding == 100 and sc.preferred_outstanding == 0
    assert latest_share_count(c, "99999999", date(2026, 12, 2)) is None


def _reader(frame):
    calls = []

    def read(ticker, start, end):
        calls.append((ticker, start, end))
        return frame

    read.calls = calls
    return read


def test_fetch_close_uses_last_trading_day_on_or_before_as_of(tmp_path):
    df = pd.DataFrame({"Close": [100, 110, 0]}, index=pd.to_datetime(["2026-11-27", "2026-11-28", "2026-11-30"]))
    rd = _reader(df)
    # 11-29(일요일) 기준 → 11-28 종가. 11-30 행은 기준일 뒤라 무시
    p = fetch_close("192820", date(2026, 11, 29), cache_dir=tmp_path, reader=rd)
    assert (p.close, p.trade_date, p.source) == (110.0, "2026-11-28", "fdr:naver")
    # 캐시 적중: reader를 다시 부르지 않음
    fetch_close("192820", date(2026, 11, 29), cache_dir=tmp_path, reader=rd)
    assert len(rd.calls) == 1


def test_fetch_close_zero_close_skipped_and_empty_raises(tmp_path):
    df = pd.DataFrame({"Close": [100, 0]}, index=pd.to_datetime(["2026-11-27", "2026-11-30"]))
    assert fetch_close("x", date(2026, 11, 30), cache_dir=None, reader=_reader(df)).trade_date == "2026-11-27"
    with pytest.raises(LookupError):
        fetch_close("y", date(2026, 11, 30), cache_dir=None, reader=_reader(pd.DataFrame()))


def test_manual_price():
    p = manual_price("192820", 150000, date(2026, 12, 1), date(2026, 12, 2))
    assert p.source == "user" and p.close == 150000
    with pytest.raises(ValueError):
        manual_price("x", 0, date(2026, 12, 1), date(2026, 12, 2))


def test_blank_quarterly_share_table_falls_back_to_earlier_report(make_client, fake_dart):
    """분기보고서에 주식총수 표가 비어 있으면(합계·비고 행만) 반기보고서로 넘어가고 기록한다."""
    corp = "01009789"
    blank = [{"rcept_no": "20261116000009", "se": s, "istc_totqy": "-", "tesstk_co": "-", "stlm_dt": "2026-09-30"}
             for s in ("합계", "비고")]
    fake_dart.add("stockTotqySttus.json", {"corp_code": corp, "bsns_year": "2026", "reprt_code": "11014"},
                  {"status": "000", "message": "정상", "list": blank})
    fake_dart.add("stockTotqySttus.json", {"corp_code": corp, "bsns_year": "2026", "reprt_code": "11012"},
                  {"status": "000", "message": "정상", "list": share_rows("20260814000001", "2026-06-30", pref=None)})
    sc = latest_share_count(make_client(), corp, date(2026, 12, 2))
    assert sc.report == "2026 반기보고서"
    assert sc.skipped == ("2026 3분기보고서: 주식총수 표 미기재",)


def test_fetch_history_filters_range_and_caches(tmp_path):
    from screener.data.prices.fdr import fetch_history

    calls = []

    def reader(ticker, start, end):
        calls.append(ticker)
        idx = pd.to_datetime(["2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"])
        return pd.DataFrame({"Close": [100.0, 0.0, 102.0, 103.0, 999.0]}, index=idx)

    h = fetch_history("KS11", date(2026, 11, 28), date(2026, 12, 2), cache_dir=tmp_path, reader=reader)
    assert list(h.closes) == [102.0, 103.0]  # 범위 밖·0 제외
    assert h.source == "fdr:KS11"
    again = fetch_history("KS11", date(2026, 11, 28), date(2026, 12, 2), cache_dir=tmp_path, reader=reader)
    assert calls == ["KS11"] and list(again.closes) == [102.0, 103.0]
    with pytest.raises(LookupError):
        fetch_history("X", date(2027, 1, 1), date(2027, 1, 5), cache_dir=None, reader=reader)
