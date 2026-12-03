"""공통 테스트 도구: 네트워크 없이 DART 응답을 흉내 내는 가짜 fetch."""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
TEST_KEY = "TESTKEY0123456789abcdef0123456789abcdef"



class FakeDart:
    """(endpoint, params) → 응답을 등록해 두는 가짜 서버.

    Attributes:
        calls: 받은 요청 (endpoint, params) 목록. params에는 인증키가 그대로 들어 있다.
    """

    def __init__(self) -> None:
        self.routes: dict[tuple[str, frozenset], Any] = {}
        self.default: Any = {"status": "013", "message": "조회된 데이타가 없습니다."}
        self.calls: list[tuple[str, dict[str, str]]] = []

    def add(self, endpoint: str, params: Mapping[str, str], body: Any) -> None:
        """응답 등록. body가 dict면 JSON, bytes면 그대로, Exception이면 발생."""
        self.routes[(endpoint, frozenset(params.items()))] = body

    def __call__(self, url: str, timeout: float) -> bytes:
        parsed = urllib.parse.urlparse(url)
        endpoint = parsed.path.rsplit("/", 1)[-1]
        params = dict(urllib.parse.parse_qsl(parsed.query))
        self.calls.append((endpoint, dict(params)))
        params.pop("crtfc_key", None)
        body = self.routes.get((endpoint, frozenset(params.items())), self.default)
        if isinstance(body, Exception):
            raise body
        if callable(body):
            body = body()
        if isinstance(body, bytes):
            return body
        return json.dumps(body, ensure_ascii=False).encode("utf-8")


@pytest.fixture
def fake_dart() -> FakeDart:
    return FakeDart()


@pytest.fixture
def make_client(tmp_path: Path, fake_dart: FakeDart) -> Callable[..., Any]:
    """가짜 서버에 붙은 DartClient 생성기(캐시는 tmp_path)."""
    from screener.data.dart.client import DartClient

    def _make(**kw: Any) -> DartClient:
        kw.setdefault("min_interval", 0.0)
        kw.setdefault("backoff", 0.0)
        return DartClient(api_key=TEST_KEY, cache_dir=tmp_path / "dart", fetch=fake_dart, **kw)

    return _make


def load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / "dart" / name).read_text(encoding="utf-8"))


def stmt_row(sj_div: str, account_id: str, account_nm: str, cur: str | None, prior: str | None = None,
             rcept_no: str = "20260318000001", ord_: int = 1, currency: str = "KRW") -> dict[str, str]:
    """fnlttSinglAcntAll 응답 행(실제 응답과 같은 키)."""
    return {
        "rcept_no": rcept_no, "reprt_code": "11011", "bsns_year": "2025", "corp_code": "00000001",
        "sj_div": sj_div, "sj_nm": "", "account_id": account_id, "account_nm": account_nm,
        "account_detail": "-", "thstrm_nm": "제 10 기", "thstrm_amount": cur if cur is not None else "",
        "frmtrm_nm": "제 9 기", "frmtrm_amount": prior if prior is not None else "",
        "ord": str(ord_), "currency": currency,
    }
