"""FinanceDataReader 종가 어댑터.

국내 종목 일별 시세는 FinanceDataReader가 Naver(fchart.stock.naver.com)에서 받는다.
기준일(as_of)이 휴일이면 그 이전 마지막 거래일 종가를 쓰고 실제 날짜를 기록한다.
조회 결과는 ``data/cache/prices/``에 저장해 같은 기준일 재실행 시 다시 받지 않는다.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

SOURCE = "fdr:naver"
LOOKBACK_DAYS = 14
"""기준일 이전 거래일을 찾을 때 거슬러 보는 일수."""

Reader = Callable[[str, str, str], pd.DataFrame]
"""(ticker, start, end) → Close 열과 날짜 인덱스를 가진 표."""


@dataclass(frozen=True)
class PricePoint:
    """종가 한 건(원)."""

    ticker: str
    close: float
    trade_date: str
    as_of: str
    source: str
    fetched_at: str


def _fdr_reader(ticker: str, start: str, end: str) -> pd.DataFrame:
    import FinanceDataReader as fdr  # 선택 의존성: pip install -e ".[data]"

    return fdr.DataReader(ticker, start, end)


def fetch_close(
    ticker: str,
    as_of: date,
    *,
    cache_dir: str | Path | None = Path("data/cache/prices"),
    reader: Reader | None = None,
) -> PricePoint:
    """기준일 이전 마지막 거래일 종가.

    Raises:
        LookupError: 기준일 이전 LOOKBACK_DAYS 안에 거래 기록이 없을 때(거래정지 등).
    """
    path = Path(cache_dir) / f"{ticker}_{as_of.isoformat()}.json" if cache_dir else None
    if path is not None and path.exists():
        return PricePoint(**json.loads(path.read_text(encoding="utf-8")))
    start = (as_of - timedelta(days=LOOKBACK_DAYS)).isoformat()
    df = (reader or _fdr_reader)(ticker, start, as_of.isoformat())
    if df is None or df.empty or "Close" not in df.columns:
        raise LookupError(f"{ticker}: {start}~{as_of} 시세 없음(거래정지·상장 전 여부 확인)")
    idx = pd.to_datetime(df.index)
    mask = idx.date <= as_of
    closes = df.loc[mask, "Close"].dropna()
    closes = closes[closes > 0]
    if closes.empty:
        raise LookupError(f"{ticker}: {as_of} 이전 유효 종가 없음")
    point = PricePoint(
        ticker=ticker,
        close=float(closes.iloc[-1]),
        trade_date=pd.Timestamp(closes.index[-1]).date().isoformat(),
        as_of=as_of.isoformat(),
        source=SOURCE,
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(point), ensure_ascii=False), encoding="utf-8")
    return point


def manual_price(ticker: str, close: float, trade_date: date, as_of: date) -> PricePoint:
    """시세를 받을 수 없을 때 수기로 넣는 종가(source="user")."""
    if close <= 0:
        raise ValueError(f"{ticker}: 종가는 양수여야 함({close})")
    return PricePoint(
        ticker=ticker, close=float(close), trade_date=trade_date.isoformat(), as_of=as_of.isoformat(),
        source="user", fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


@dataclass(frozen=True)
class PriceHistory:
    """일별 종가 시계열(베타 회귀용).

    Attributes:
        ticker: 종목코드 또는 지수 코드(예: KS11 = KOSPI).
        closes: 날짜 인덱스(Timestamp) → 종가.
        start, end: 요청 기간(ISO 날짜).
        source: 출처 표기.
        fetched_at: 받은 시각(UTC).
    """

    ticker: str
    closes: pd.Series
    start: str
    end: str
    source: str
    fetched_at: str


def fetch_history(
    ticker: str,
    start: date,
    end: date,
    *,
    cache_dir: str | Path | None = Path("data/cache/prices/history"),
    reader: Reader | None = None,
) -> PriceHistory:
    """기간 일별 종가. ``data/cache/prices/history/``에 JSON으로 저장해 재사용한다.

    Raises:
        LookupError: 기간 안에 유효 종가가 없을 때.
    """
    path = Path(cache_dir) / f"{ticker}_{start.isoformat()}_{end.isoformat()}.json" if cache_dir else None
    if path is not None and path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        s = pd.Series(d["closes"], dtype=float)
        s.index = pd.to_datetime(s.index)
        return PriceHistory(d["ticker"], s.sort_index(), d["start"], d["end"], d["source"], d["fetched_at"])
    df = (reader or _fdr_reader)(ticker, start.isoformat(), end.isoformat())
    if df is None or df.empty or "Close" not in df.columns:
        raise LookupError(f"{ticker}: {start}~{end} 시세 없음")
    closes = df["Close"].dropna()
    closes = closes[closes > 0]
    closes.index = pd.to_datetime(closes.index)
    closes = closes[(closes.index.date >= start) & (closes.index.date <= end)].sort_index().astype(float)
    if closes.empty:
        raise LookupError(f"{ticker}: {start}~{end} 유효 종가 없음")
    hist = PriceHistory(ticker, closes, start.isoformat(), end.isoformat(), f"fdr:{ticker}",
                        datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"ticker": ticker, "start": hist.start, "end": hist.end, "source": hist.source,
                   "fetched_at": hist.fetched_at,
                   "closes": {d.date().isoformat(): v for d, v in closes.items()}}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return hist
