"""DartClient: 상태 코드 처리, 캐시, 키 비노출, corpCode zip 검증."""

from __future__ import annotations

import io
import urllib.error
import zipfile

import pytest

from conftest import TEST_KEY
from screener.data.dart.client import (
    DartApiError,
    DartAuthError,
    DartCallBudgetExceeded,
    DartClient,
    DartRateLimitError,
    parse_corp_code_zip,
)

P = {"corp_code": "00000001"}


def test_ok_response_is_cached_and_second_call_uses_no_network(make_client, fake_dart):
    fake_dart.add("company.json", P, {"status": "000", "message": "정상", "induty_code": "20423"})
    c = make_client()
    a = c.get_json("company", P)
    b = c.get_json("company", P)
    assert a["induty_code"] == b["induty_code"] == "20423"
    assert "_fetched_at" in a
    assert c.network_calls == 1 and c.cache_hits == 1
    # 새 클라이언트도 같은 캐시를 읽는다(중단 후 재실행 시 이어받기)
    c2 = make_client()
    assert c2.get_json("company", P)["induty_code"] == "20423"
    assert c2.network_calls == 0


def test_no_data_013_returns_none_and_is_cached(make_client, fake_dart):
    c = make_client()
    assert c.get_json("company", P) is None
    assert c.get_json("company", P) is None
    assert c.network_calls == 1


def test_rate_limit_020_raises_and_is_not_cached(make_client, fake_dart):
    fake_dart.add("company.json", P, {"status": "020", "message": "요청 제한을 초과하였습니다."})
    c = make_client()
    with pytest.raises(DartRateLimitError):
        c.get_json("company", P)
    # 다음 날 같은 요청은 다시 네트워크로 간다(캐시에 오류를 남기지 않음)
    fake_dart.add("company.json", P, {"status": "000", "message": "정상", "induty_code": "1"})
    assert c.get_json("company", P)["induty_code"] == "1"


@pytest.mark.parametrize("status", ["010", "011", "012", "901"])
def test_auth_errors(make_client, fake_dart, status):
    fake_dart.add("company.json", P, {"status": status, "message": "키 오류"})
    with pytest.raises(DartAuthError):
        make_client().get_json("company", P)


def test_other_status_raises_api_error(make_client, fake_dart):
    fake_dart.add("company.json", P, {"status": "100", "message": "필드의 부적절한 값"})
    with pytest.raises(DartApiError) as e:
        make_client().get_json("company", P)
    assert e.value.status == "100"


def test_network_error_retries_then_succeeds(make_client, fake_dart):
    seq = [urllib.error.URLError(ConnectionResetError(104, "reset")), ConnectionResetError(104, "reset")]

    def flaky():
        if seq:
            raise seq.pop(0)
        return {"status": "000", "message": "정상", "x": 1}

    fake_dart.add("company.json", P, flaky)
    c = make_client(retries=3)
    assert c.get_json("company", P)["x"] == 1
    assert c.network_calls == 3


def test_key_never_appears_in_cache_errors_or_repr(make_client, fake_dart, tmp_path):
    fake_dart.add("company.json", P, {"status": "000", "message": "정상"})
    fake_dart.add("company.json", {"corp_code": "2"}, urllib.error.URLError("boom"))
    c = make_client(retries=1)
    c.get_json("company", P)
    with pytest.raises(DartApiError) as e:
        c.get_json("company", {"corp_code": "2"})
    assert TEST_KEY not in str(e.value)
    assert TEST_KEY not in repr(c)
    for f in (tmp_path / "dart").rglob("*"):
        assert TEST_KEY not in str(f)
        if f.is_file():
            assert TEST_KEY not in f.read_text(encoding="utf-8")
    # 실제 요청에는 키가 실렸다
    assert fake_dart.calls[0][1]["crtfc_key"] == TEST_KEY


def test_missing_env_key_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("DART_API_KEY", raising=False)
    with pytest.raises(DartAuthError):
        DartClient(cache_dir=tmp_path)


def test_call_budget(make_client, fake_dart):
    c = make_client(max_calls=1)
    c.get_json("company", P)
    with pytest.raises(DartCallBudgetExceeded):
        c.get_json("company", {"corp_code": "x"})


def _corp_zip(xml: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("CORPCODE.xml", xml)
    return buf.getvalue()


XML = (
    "<?xml version='1.0' encoding='UTF-8'?><result>"
    "<list><corp_code>01009789</corp_code><corp_name>코스맥스</corp_name><stock_code>192820</stock_code>"
    "<modify_date>20250101</modify_date></list>"
    "<list><corp_code>00000002</corp_code><corp_name>비상장</corp_name><stock_code> </stock_code>"
    "<modify_date>20250101</modify_date></list></result>"
)


def test_corp_code_zip_parsing_and_listed_filter(make_client, fake_dart):
    from screener.data.dart.corp import listed_corps

    fake_dart.add("corpCode.xml", {}, _corp_zip(XML))
    c = make_client()
    df = listed_corps(c)
    assert df.to_dict("records") == [{"corp_code": "01009789", "corp_name": "코스맥스", "stock_code": "192820"}]
    listed_corps(c)  # 두 번째는 캐시
    assert c.network_calls == 1


def test_truncated_zip_raises_and_is_not_saved(make_client, fake_dart, tmp_path):
    data = _corp_zip(XML * 1)
    fake_dart.add("corpCode.xml", {}, data[: len(data) // 2])
    c = make_client()
    with pytest.raises(DartApiError, match="손상"):
        c.download_corp_codes()
    assert not (tmp_path / "dart" / "corpCode" / "corpCode.zip").exists()
    with pytest.raises(DartApiError):
        parse_corp_code_zip(b"not a zip")


def test_corp_code_error_response_is_json(make_client, fake_dart):
    fake_dart.add("corpCode.xml", {}, {"status": "020", "message": "요청 제한"})
    with pytest.raises(DartRateLimitError):
        make_client().download_corp_codes()
