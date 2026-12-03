"""컨센서스 입력 저장소 테스트."""

from __future__ import annotations

import pytest

from screener import sample
from screener.consensus.store import (
    ComparisonKey,
    ConsensusStore,
    forward_per,
    forward_per_from_eps,
    with_value,
)

EOK = sample.EOK
KEY = ComparisonKey("S01", "net_income", "2027-12-31")


def _add(store: ConsensusStore, name: str, value: float, entered: str, stype="single_broker", **kw):
    args = dict(ticker="S01", metric="net_income", target_fiscal_period_end="2027-12-31",
                value=value, source_name=name, source_type=stype, entered_at=entered)
    args.update(kw)
    return store.add(**args)


@pytest.fixture
def store(tmp_path) -> ConsensusStore:
    return ConsensusStore(tmp_path / "private" / "consensus.csv")


def test_add_get_delete_persist(store, tmp_path):
    a = _add(store, "증권사 A", 540 * EOK, "2026-11-12", source_url="https://example.com/a",
             analyst_count=None, estimate_as_of="2026-11-10")
    b = _add(store, "증권사 B", 500 * EOK, "2026-11-13")
    assert (a.id, b.id) == ("000001", "000002")
    assert store.path.exists()
    reloaded = ConsensusStore(store.path)
    assert reloaded.get(a.id) == a and reloaded.get(b.id) == b
    reloaded.delete(b.id)
    assert [e.id for e in ConsensusStore(store.path).entries()] == [a.id]
    with pytest.raises(KeyError):
        reloaded.delete("999999")


def test_validation(store):
    with pytest.raises(ValueError, match="source_type"):
        _add(store, "A", 1.0, "2026-11-12", stype="broker")
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        _add(store, "A", 1.0, "2026/11/12")
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        _add(store, "A", 1.0, "2026-11-12", target_fiscal_period_end="+1y")
    with pytest.raises(ValueError, match="analyst_count"):
        _add(store, "A", 1.0, "2026-11-12", analyst_count=0)
    with pytest.raises(ValueError, match="supersedes"):
        _add(store, "A", 1.0, "2026-11-12", supersedes="000099")


def test_mockup_forward_per(store):
    """예시 3개 입력(540, 510, 600억, 시총 2,352억) → 4.36 / 4.61 / 3.92, 평균 550억 → 4.28."""
    for name, stype, entered, target, value in sample.CONSENSUS:
        _add(store, name, value, entered, stype=stype, target_fiscal_period_end=target)
    mcap = sample.COMPANY["market_cap"]
    pers = [round(forward_per(mcap, e.value).value, 2) for e in store.entries("S01")]
    assert pers == [4.36, 4.61, 3.92]
    avg = store.average(KEY, "2026-11-30", mixed=True)
    assert avg.value == pytest.approx(550 * EOK)
    assert avg.n_sources == 3 and avg.mixed
    assert avg.label.startswith("선택 입력 평균")
    assert round(forward_per(mcap, avg.value).value, 2) == 4.28


def test_mixed_types_require_explicit_option(store):
    _add(store, "증권사 A", 540.0, "2026-11-12")
    _add(store, "내 전망", 600.0, "2026-11-30", stype="own_view")
    with pytest.raises(ValueError, match="섞여"):
        store.average(KEY, "2026-12-01")
    by_type = store.averages_by_type(KEY, "2026-12-01")
    assert by_type["single_broker"].value == 540.0
    assert by_type["own_view"].value == 600.0
    assert store.average(KEY, "2026-12-01", source_types=["single_broker"]).value == 540.0


def test_history_and_latest_per_source(store):
    _add(store, "증권사 A", 500.0, "2026-09-01")
    _add(store, "증권사 A", 540.0, "2026-11-12")
    _add(store, "증권사 C", 510.0, "2026-11-20")
    assert [e.value for e in store.history(KEY)] == [500.0, 540.0, 510.0]
    avg = store.average(KEY, "2026-11-30")
    assert avg.value == pytest.approx((540 + 510) / 2)  # A는 최신값 하나만
    assert avg.n_sources == 2
    # 기준일을 앞당기면 그 시점 최신값
    assert store.average(KEY, "2026-10-01").value == 500.0
    assert store.average(KEY, "2026-01-01").value is None
    rev = store.revisions(KEY, "증권사 A")
    assert [r.change for r in rev] == [None, 40.0]
    assert rev[1].change_pct == pytest.approx(0.08)


def test_supersedes_correction(store):
    a = _add(store, "증권사 A", 5400.0, "2026-11-12", note="오타")
    fix = store.add(**{**with_value(a, 540.0), "entered_at": "2026-11-13"})
    assert store.average(KEY, "2026-11-30").value == 540.0
    assert store.average(KEY, "2026-11-12").value == 5400.0  # 정정 전 시점
    assert [r.entry.id for r in store.revisions(KEY, "증권사 A")] == [fix.id]
    with pytest.raises(ValueError, match="정정"):
        store.delete(a.id)


def test_different_keys_not_mixed(store):
    _add(store, "증권사 A", 540.0, "2026-11-12")
    _add(store, "증권사 B", 999.0, "2026-11-12", target_fiscal_period_end="2028-12-31")
    _add(store, "증권사 C", 777.0, "2026-11-12", eps_basis="normalized")
    _add(store, "증권사 D", 3000.0, "2026-11-12", metric="eps", unit="KRW_per_share")
    _add(store, "증권사 E", 888.0, "2026-11-12", owner_basis="total")
    avg = store.average(KEY, "2026-11-30")
    assert avg.value == 540.0 and avg.n_sources == 1
    assert len(store.keys("S01")) == 5
    # 같은 출처라도 비교 키가 다르면 전망 변화로 잇지 않음
    _add(store, "증권사 A", 600.0, "2026-11-20", eps_basis="normalized")
    assert [r.change for r in store.revisions(KEY, "증권사 A")] == [None]
    with pytest.raises(ValueError, match="비교 키"):
        a = store.history(KEY, "증권사 A")[0]
        store.add(**{**with_value(a, 1.0), "eps_basis": "normalized", "entered_at": "2026-11-21"})


def test_basis_date_prefers_estimate_as_of(store):
    # 늦게 입력했지만 전망 기준일이 더 이른 리포트
    _add(store, "증권사 A", 500.0, "2026-11-20", estimate_as_of="2026-10-01")
    _add(store, "증권사 A", 540.0, "2026-11-15", estimate_as_of="2026-11-10")
    _add(store, "증권사 C", 510.0, "2026-11-25")  # 기준일 모름 → 입력일로 대체
    avg = store.average(KEY, "2026-11-30")
    assert avg.value == pytest.approx((540 + 510) / 2)  # A는 전망 기준일상 최신값 540
    assert avg.date_fallback_sources == ("증권사 C",)
    # 입력은 11-20이지만 전망 기준일 10-01 → 10월 시점 평균에 포함
    assert store.average(KEY, "2026-10-31").value == 500.0
    assert [r.entry.value for r in store.revisions(KEY, "증권사 A")] == [500.0, 540.0]
    e = store.history(KEY, "증권사 C")[0]
    assert e.basis_date == "2026-11-25" and e.basis_date_fallback


def test_forward_per_edge_cases():
    assert forward_per(1000.0, 0.0).value is None
    assert forward_per_from_eps(24000.0, 3000.0).value == pytest.approx(8.0)
    assert forward_per_from_eps(24000.0, -1.0).reason is not None
    r = forward_per(1000.0, 100.0, sources={"market_cap": "auto"})
    assert dict(r.sources) == {"market_cap": "auto", "expected_net_income": "user"}
