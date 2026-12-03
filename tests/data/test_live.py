"""실제 서버 호출 확인(``python -m pytest -m live``). 키·네트워크가 없으면 건너뛴다."""

from __future__ import annotations

import os
from datetime import date

import pytest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("DART_API_KEY"), reason="DART_API_KEY 없음"),
]


def test_dart_cosmax_fy2025_annual():
    from screener.data.account_map import load_account_map
    from screener.data.dart.client import DartClient
    from screener.data.dart.financials import fetch_annual, normalize

    raw = fetch_annual(DartClient(), "01009789", 2025)
    assert raw is not None and raw.consolidation == "연결"
    ns = normalize(raw, load_account_map())
    assert ns.value("net_income_owner") is not None and ns.value("equity_owner") > 0
    assert ns.value("total_assets") == pytest.approx(ns.value("total_liabilities") + ns.value("equity_total"))


def test_fdr_close():
    pytest.importorskip("FinanceDataReader")
    from screener.data.prices.fdr import fetch_close

    p = fetch_close("192820", date.today(), cache_dir=None)
    assert p.close > 0 and p.source == "fdr:naver"
