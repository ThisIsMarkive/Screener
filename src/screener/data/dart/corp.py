"""상장사 고유번호와 기업개황(업종코드) 조회."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import pandas as pd

from screener.data.dart.client import DartClient


@dataclass(frozen=True)
class CompanyInfo:
    """기업개황(company.json)에서 쓰는 항목.

    Attributes:
        corp_code: DART 고유번호(8자리).
        corp_name: 정식 법인명.
        stock_name: 종목명.
        stock_code: 종목코드(6자리).
        corp_cls: Y 유가증권, K 코스닥, N 코넥스, E 기타.
        induty_code: 한국표준산업분류 코드(DART가 세분류 없이 앞자리만 주는 경우가 있다).
        acc_mt: 결산월("12").
        fetched_at: 조회 시각(UTC ISO).
    """

    corp_code: str
    corp_name: str
    stock_name: str
    stock_code: str
    corp_cls: str
    induty_code: str
    acc_mt: str
    fetched_at: str


def listed_corps(client: DartClient, max_age_days: float = 7.0) -> pd.DataFrame:
    """종목코드가 있는 회사만 남긴 고유번호 표(corp_code, corp_name, stock_code)."""
    frame = client.download_corp_codes(max_age_days=max_age_days)
    out = frame.loc[frame["stock_code"] != "", ["corp_code", "corp_name", "stock_code"]].reset_index(drop=True)
    out.attrs["fetched_at"] = frame.attrs.get("fetched_at")
    return out


def company_info(client: DartClient, corp_code: str) -> CompanyInfo | None:
    """기업개황 조회. DART에 정보가 없으면 None."""
    body = client.get_json("company", {"corp_code": corp_code})
    if body is None:
        return None
    return CompanyInfo(
        corp_code=corp_code,
        corp_name=str(body.get("corp_name", "")),
        stock_name=str(body.get("stock_name", "")),
        stock_code=str(body.get("stock_code", "")).strip(),
        corp_cls=str(body.get("corp_cls", "")),
        induty_code=str(body.get("induty_code", "")).strip(),
        acc_mt=str(body.get("acc_mt", "")),
        fetched_at=str(body.get("_fetched_at", "")),
    )


def scan_industry_codes(
    client: DartClient,
    corp_codes: Iterable[str],
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """여러 회사의 기업개황을 모아 표로 만든다(캐시를 쓰므로 중단 후 다시 실행하면 이어서 받는다).

    Returns:
        CompanyInfo 필드를 열로 가진 표. 정보가 없는 회사는 빠진다.
    """
    codes = list(corp_codes)
    rows = []
    for i, code in enumerate(codes, 1):
        info = company_info(client, code)
        if info is not None:
            rows.append(info.__dict__)
        if progress is not None:
            progress(i, len(codes))
    return pd.DataFrame(rows, columns=list(CompanyInfo.__dataclass_fields__))
