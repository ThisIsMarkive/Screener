"""스크리닝 판정 테스트."""

from __future__ import annotations

import pandas as pd
import pytest

from screener import sample
from screener.screening.classify import (
    VERDICT_ABOVE_MEDIAN,
    VERDICT_CANDIDATE,
    VERDICT_EXCLUDED,
    VERDICT_LOSS,
    VERDICT_NOT_EVALUATED,
    VERDICT_WATCH,
    ScreeningConfig,
    classify,
    headline,
    load_config,
)


@pytest.fixture
def mock_df() -> pd.DataFrame:
    return sample.screening_frame()


def test_mockup_reproduced(mock_df):
    """예시 24개사, r 9% g 2% → 후보 3, 제외 8, 판정 불가(적자) 1."""
    res = classify(mock_df, 0.09, 0.02, load_config())
    c = res.counts()
    assert c[VERDICT_CANDIDATE] == 3
    assert c[VERDICT_EXCLUDED] == 8
    assert c[VERDICT_LOSS] == 1
    t = res.table.set_index("name")
    assert set(t.index[t["verdict"] == VERDICT_CANDIDATE]) == {"가나화학", "다라소재", "마바케미칼"}
    assert t.loc["가나화학", "reason"] == "ROE 10.0%에 비해 PBR이 정당 수준의 42%"
    assert t.loc["카타폴리머", "reason"].startswith("순이익이 영업이익의 3.2배")
    assert t.loc["파하소재", "verdict"] == VERDICT_LOSS
    assert t.loc["파하소재", "reason"] == "ROE -1.5% ≤ 0: 정당 PBR이 0 이하라 비교할 수 없음"
    assert t.loc["자차유화", "reason"] == "ROE 2.0%가 자본비용 9.0%보다 낮아 할인이 정당"
    assert headline(res) == (
        "저PBR 12개사 중 3개사만 수익성에 비해 싸다. 8개사는 할인에 이유가 있고 1개사는 적자로 판정하지 않았다"
    )


def test_mockup_medians(mock_df):
    res = classify(mock_df, 0.09, 0.02)
    grp = res.peer_groups["업종:화학"]
    assert grp.n == 24 and not grp.fallback_used
    assert grp.pbr_quantiles["q50"] == pytest.approx(0.725)  # (0.70 + 0.75) / 2
    assert grp.roe_quantiles["q50"] == pytest.approx(0.0775)  # (7.5% + 8.0%) / 2


def test_thresholds_change_result(mock_df):
    # 후보 3개사의 실제/정당 비율: 다라 41%, 가나 42%, 마바 57%
    strict = classify(mock_df, 0.09, 0.02, ScreeningConfig(candidate_ratio=0.415, justified_ratio=0.8))
    t = strict.table.set_index("name")["verdict"]
    assert t["다라소재"] == VERDICT_CANDIDATE
    assert t["가나화학"] == VERDICT_WATCH and t["마바케미칼"] == VERDICT_WATCH
    tight = classify(mock_df, 0.09, 0.02, ScreeningConfig(candidate_ratio=0.45, justified_ratio=0.5))
    assert tight.table.set_index("name").loc["마바케미칼", "verdict"] == VERDICT_EXCLUDED
    assert tight.counts()[VERDICT_EXCLUDED] == 9


def test_config_validation(tmp_path):
    with pytest.raises(ValueError):
        ScreeningConfig(candidate_ratio=0.9, justified_ratio=0.8)
    p = tmp_path / "s.yaml"
    p.write_text("candidate_ratio: 0.5\nmin_peers: 5\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg == ScreeningConfig(candidate_ratio=0.5, justified_ratio=0.8, min_peers=5)
    p.write_text("candidat_ratio: 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="알 수 없는 설정 키"):
        load_config(p)


def _small_sectors() -> pd.DataFrame:
    df = sample.screening_frame()
    df.loc[:4, "sector"] = "정밀화학"  # 5개사
    df.loc[5:9, "sector"] = "석유화학"  # 5개사
    df.loc[10:, "sector"] = "기초화학"  # 14개사
    return df


def test_fallback_to_parent_sector():
    df = _small_sectors()
    parent = {"정밀화학": "화학", "석유화학": "화학", "기초화학": "화학"}
    res = classify(df, 0.09, 0.02, sector_parent=parent)
    assert set(res.table["peer_group"]) == {"상위 업종:화학"}
    grp = res.peer_groups["상위 업종:화학"]
    assert grp.fallback_used and grp.n == 24
    assert grp.fallback_paths["정밀화학"] == ("업종:정밀화학(n=5)", "상위 업종:화학(n=24)")


def test_fallback_to_all_when_no_parent():
    res = classify(_small_sectors(), 0.09, 0.02)
    assert set(res.table["peer_group"]) == {"전체"}
    assert res.peer_groups["전체"].fallback_paths["기초화학"][-1] == "전체(n=24)"


def test_no_fallback_when_enough_peers():
    res = classify(_small_sectors(), 0.09, 0.02, ScreeningConfig(min_peers=5))
    assert "업종:정밀화학" in res.peer_groups
    assert not any(g.fallback_used for g in res.peer_groups.values())


def test_custom_peers():
    df = sample.screening_frame()
    # 가나화학을 PBR이 낮은 3개사와만 비교 → 중앙값이 낮아져 중앙값 이상
    res = classify(df, 0.09, 0.02, custom_peers={"S01": ["S04", "S05", "S07"]})
    row = res.table.set_index("ticker").loc["S01"]
    assert row["peer_group"] == "사용자 지정:S01"
    assert row["verdict"] == VERDICT_ABOVE_MEDIAN
    assert res.peer_groups["사용자 지정:S01"].n == 4
    with pytest.raises(ValueError):
        classify(df, 0.09, 0.02, custom_peers={"S01": ["NOPE"]})


def test_exclusions_recorded():
    df = sample.screening_frame()
    df.loc[1, "pbr"] = float("nan")
    df.loc[2, "pbr"] = -0.1
    df["exclude"] = ""
    df.loc[3, "exclude"] = "금융업"
    res = classify(df, 0.09, 0.02)
    grp = res.peer_groups["업종:화학"]
    assert grp.n == 21
    assert grp.excluded == {"S02": "결측: pbr", "S03": "PBR ≤ 0(자본잠식)", "S04": "사용자 제외: 금융업"}
    t = res.table.set_index("ticker")
    assert (t.loc[["S02", "S03", "S04"], "verdict"] == VERDICT_NOT_EVALUATED).all()


def test_assumptions_recorded(mock_df):
    res = classify(mock_df, 0.09, 0.02, sources={"r": "derived"})
    a = res.assumptions()
    assert a["r"] == 0.09 and a["g"] == 0.02
    assert a["candidate_ratio"] == 0.6 and a["min_peers"] == 15
    assert a["sources"] == {"r": "derived", "g": "user"}
    assert (res.table["peer_group"] == "업종:화학").all()


def test_loss_firm_above_median_and_headline_without_loss():
    df = sample.screening_frame()
    df.loc[df["name"] == "파하소재", "pbr"] = 1.5  # 적자지만 PBR이 중앙값 이상
    res = classify(df, 0.09, 0.02)
    row = res.table.set_index("name").loc["파하소재"]
    assert row["verdict"] == VERDICT_LOSS and not row["below_median"]
    h = headline(res)
    assert "적자" not in h and h.endswith("할인에 이유가 있다")
    c = res.counts()
    n_low = c.get(VERDICT_CANDIDATE, 0) + c.get(VERDICT_WATCH, 0) + c.get(VERDICT_EXCLUDED, 0)
    assert h.startswith(f"저PBR {n_low}개사")


def test_invalid_inputs(mock_df):
    with pytest.raises(ValueError):
        classify(mock_df, 0.09, 0.09)
    with pytest.raises(ValueError, match="필수 열"):
        classify(mock_df.drop(columns="pbr"), 0.09, 0.02)


def test_headline_without_candidates():
    import pandas as pd

    df = pd.DataFrame({"ticker": list("abcd"), "name": list("abcd"), "sector": "x",
                       "roe": [0.02, 0.03, 0.15, 0.20], "pbr": [0.5, 0.6, 2.0, 3.0]})
    res = classify(df, r=0.12, g=0.02, config=ScreeningConfig(min_peers=3))
    assert headline(res).startswith("저PBR 2개사 중 수익성에 비해 싼 기업은 없다. 2개사는 할인에 이유가 있다")
