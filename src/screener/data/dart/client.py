"""DART OpenAPI 호출과 원응답 캐시.

- 인증키는 환경변수 ``DART_API_KEY``에서만 읽는다. 캐시 경로·예외 메시지·로그에 키를 넣지 않는다.
- 정상(000)과 데이터 없음(013) 응답은 원문 그대로 캐시한다. 같은 요청을 다시 하면 네트워크를 쓰지 않는다.
- 한도 초과(020)는 즉시 중단한다. 이미 받은 응답은 캐시에 있으므로 다음 실행이 이어서 받는다.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

BASE_URL = "https://opendart.fss.or.kr/api"
ENV_KEY = "DART_API_KEY"

STATUS_OK = "000"
STATUS_NO_DATA = "013"
STATUS_RATE_LIMIT = "020"
AUTH_STATUSES = frozenset({"010", "011", "012", "901"})
"""010 미등록 키, 011 사용할 수 없는 키, 012 접근할 수 없는 IP, 901 개인정보 보유기간 만료 키."""


class DartApiError(RuntimeError):
    """DART가 정상·데이터 없음 외의 상태를 돌려줌."""

    def __init__(self, status: str, message: str, endpoint: str) -> None:
        super().__init__(f"DART {endpoint}: status {status} ({message})")
        self.status = status
        self.message = message
        self.endpoint = endpoint


class DartAuthError(DartApiError):
    """인증키 문제(010/011/012/901)."""


class DartRateLimitError(DartApiError):
    """일 호출 한도 초과(020). 캐시된 응답은 유지되므로 다음 날 같은 명령으로 이어서 받는다."""


class DartCallBudgetExceeded(RuntimeError):
    """이번 실행에 허용한 네트워크 호출 수(max_calls)를 넘음."""


Fetcher = Callable[[str, float], bytes]
"""(url, timeout) → 응답 바이트. 테스트에서 가짜로 바꿔 끼운다."""


def _default_fetch(url: str, timeout: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (고정 https 호스트)
        return resp.read()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DartClient:
    """DART OpenAPI 클라이언트.

    Args:
        api_key: 인증키. None이면 환경변수 ``DART_API_KEY``.
        cache_dir: 원응답 캐시 폴더(git 제외 경로).
        min_interval: 네트워크 호출 사이 최소 간격(초).
        max_calls: 이번 실행에서 허용하는 네트워크 호출 수(캐시 적중은 세지 않음).
        timeout: 요청 제한 시간(초). corpCode.xml은 수 분 걸릴 수 있어 따로 늘린다.
        retries: 네트워크 오류(연결 끊김·시간 초과) 재시도 횟수. DART 상태 코드 오류는 재시도하지 않는다.
        backoff: 재시도 대기 기본값(초). 2배씩 늘린다.
        fetch: 테스트용 네트워크 함수.
    """

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: str | Path = Path("data/cache/dart"),
        *,
        min_interval: float = 0.1,
        max_calls: int = 15_000,
        timeout: float = 60.0,
        retries: int = 3,
        backoff: float = 2.0,
        fetch: Fetcher | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get(ENV_KEY)
        if not key:
            raise DartAuthError("000", f"환경변수 {ENV_KEY}가 비어 있음", "-")
        self._key = key
        self.cache_dir = Path(cache_dir)
        self.min_interval = min_interval
        self.max_calls = max_calls
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self._fetch = fetch or _default_fetch
        self.network_calls = 0
        self.cache_hits = 0
        self._last_call = 0.0

    def __repr__(self) -> str:  # 키가 repr에 찍히지 않게 한다
        return f"DartClient(cache_dir={str(self.cache_dir)!r}, network_calls={self.network_calls})"

    # ------------------------------------------------------------------ 내부
    def _url(self, endpoint: str, params: Mapping[str, str]) -> str:
        query = urllib.parse.urlencode({"crtfc_key": self._key, **params})
        return f"{BASE_URL}/{endpoint}?{query}"

    def _cache_path(self, endpoint: str, params: Mapping[str, str], suffix: str = ".json") -> Path:
        canon = json.dumps({k: str(v) for k, v in sorted(params.items())}, ensure_ascii=False)
        digest = hashlib.sha1(canon.encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / endpoint / f"{digest}{suffix}"

    def _network(self, endpoint: str, params: Mapping[str, str], timeout: float | None = None) -> bytes:
        if self.network_calls >= self.max_calls:
            raise DartCallBudgetExceeded(f"이번 실행의 호출 한도 {self.max_calls}건 도달(캐시는 유지됨)")
        last_error = ""
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            self.network_calls += 1
            try:
                return self._fetch(self._url(endpoint, params), timeout or self.timeout)
            except (urllib.error.URLError, OSError) as exc:  # URL(키 포함)을 메시지에 남기지 않는다
                last_error = f"{type(exc).__name__}: {getattr(exc, 'reason', None) or exc.__class__.__name__}"
                if attempt < self.retries:
                    time.sleep(self.backoff * 2**attempt)
        raise DartApiError("network", f"{self.retries + 1}회 시도 실패 ({last_error})", endpoint)

    # ------------------------------------------------------------------ 공개
    def get_json(self, endpoint: str, params: Mapping[str, str]) -> dict[str, Any] | None:
        """JSON 엔드포인트를 호출한다(캐시 우선).

        Args:
            endpoint: 예 ``"fnlttSinglAcntAll"`` (``.json`` 제외).
            params: 인증키를 제외한 요청 인자.

        Returns:
            정상 응답 dict(``_fetched_at`` 추가). 데이터 없음(013)이면 None.

        Raises:
            DartRateLimitError: 020.
            DartAuthError: 010/011/012/901.
            DartApiError: 그 밖의 상태, 네트워크 오류, JSON이 아닌 응답.
        """
        path = self._cache_path(endpoint, params)
        if path.exists():
            self.cache_hits += 1
            entry = json.loads(path.read_text(encoding="utf-8"))
        else:
            raw = self._network(f"{endpoint}.json", params)
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise DartApiError("parse", "JSON이 아닌 응답", endpoint) from None
            status = str(body.get("status", ""))
            message = str(body.get("message", ""))
            if status == STATUS_RATE_LIMIT:
                raise DartRateLimitError(status, message, endpoint)
            if status in AUTH_STATUSES:
                raise DartAuthError(status, message, endpoint)
            if status not in (STATUS_OK, STATUS_NO_DATA):
                raise DartApiError(status, message, endpoint)
            entry = {"endpoint": endpoint, "params": dict(params), "fetched_at": _now(), "response": body}
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        body = entry["response"]
        if str(body.get("status")) == STATUS_NO_DATA:
            return None
        return {**body, "_fetched_at": entry["fetched_at"]}

    def get_document_zip(self, rcept_no: str) -> bytes:
        """공시 원문(document.xml) zip 바이트(캐시 우선). 공시 원문은 접수 후 바뀌지 않으므로 기한 없이 캐시한다.

        Raises:
            DartRateLimitError, DartAuthError, DartApiError: 오류 응답이거나 zip이 손상됐을 때.
        """
        path = self.cache_dir / "document" / f"{rcept_no}.zip"
        if path.exists():
            self.cache_hits += 1
            return path.read_bytes()
        data = self._network("document.xml", {"rcept_no": rcept_no}, timeout=max(self.timeout, 600.0))
        if not data.startswith(b"PK"):
            status, message = _error_status(data)
            if status == STATUS_RATE_LIMIT:
                raise DartRateLimitError(status, message, "document")
            if status in AUTH_STATUSES:
                raise DartAuthError(status, message, "document")
            raise DartApiError(status, message, "document")
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                if zf.testzip() is not None:
                    raise zipfile.BadZipFile("CRC 불일치")
        except zipfile.BadZipFile as exc:
            raise DartApiError("zip", f"공시 원문 zip 손상({exc}): 다시 받으세요", "document") from None
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return data

    def download_corp_codes(self, max_age_days: float = 7.0) -> pd.DataFrame:
        """고유번호 파일(corpCode.xml)을 받아 표로 돌려준다.

        zip이 온전하지 않으면(전송 중 잘림 등) 저장하지 않고 예외를 낸다.

        Returns:
            열 corp_code, corp_name, stock_code(비상장은 ""), modify_date. attrs["fetched_at"].
        """
        path = self.cache_dir / "corpCode" / "corpCode.zip"
        meta = path.with_suffix(".meta.json")
        fresh = (
            path.exists()
            and meta.exists()
            and (time.time() - path.stat().st_mtime) < max_age_days * 86400
        )
        if fresh:
            self.cache_hits += 1
            data = path.read_bytes()
            fetched_at = json.loads(meta.read_text(encoding="utf-8"))["fetched_at"]
        else:
            data = self._network("corpCode.xml", {}, timeout=max(self.timeout, 600.0))
            if data[:1] == b"{" or data[:5] == b"<?xml":  # 오류 응답은 zip이 아니라 JSON/XML로 온다
                status, message = _error_status(data)
                if status == STATUS_RATE_LIMIT:
                    raise DartRateLimitError(status, message, "corpCode")
                if status in AUTH_STATUSES:
                    raise DartAuthError(status, message, "corpCode")
                raise DartApiError(status, message, "corpCode")
            fetched_at = _now()
        frame = parse_corp_code_zip(data)
        if not fresh:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            meta.write_text(json.dumps({"fetched_at": fetched_at}), encoding="utf-8")
        frame.attrs["fetched_at"] = fetched_at
        return frame


def _error_status(data: bytes) -> tuple[str, str]:
    text = data.decode("utf-8", errors="replace")
    try:
        body = json.loads(text)
        return str(body.get("status", "?")), str(body.get("message", ""))
    except json.JSONDecodeError:
        try:
            root = ET.fromstring(text)
            return root.findtext("status", "?"), root.findtext("message", "")
        except ET.ParseError:
            return "parse", "알 수 없는 응답"


def parse_corp_code_zip(data: bytes) -> pd.DataFrame:
    """corpCode.xml zip 바이트를 표로 바꾼다.

    Raises:
        DartApiError: zip이 손상됐거나 CORPCODE.xml이 없을 때.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if zf.testzip() is not None:
                raise zipfile.BadZipFile("CRC 불일치")
            names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
            if not names:
                raise zipfile.BadZipFile("xml 없음")
            xml_bytes = zf.read(names[0])
    except zipfile.BadZipFile as exc:
        raise DartApiError("zip", f"corpCode zip 손상({exc}): 다시 받으세요", "corpCode") from None
    root = ET.fromstring(xml_bytes)
    rows = [
        {
            "corp_code": (e.findtext("corp_code") or "").strip(),
            "corp_name": (e.findtext("corp_name") or "").strip(),
            "stock_code": (e.findtext("stock_code") or "").strip(),
            "modify_date": (e.findtext("modify_date") or "").strip(),
        }
        for e in root.iter("list")
    ]
    return pd.DataFrame(rows, columns=["corp_code", "corp_name", "stock_code", "modify_date"])
