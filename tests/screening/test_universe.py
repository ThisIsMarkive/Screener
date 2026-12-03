"""대상 목록 로더와 업종코드 스캔 대조."""

from __future__ import annotations

import pandas as pd
import pytest

from screener.screening.universe import check_universe, load_universe, rule_candidates

YAML = """
label: 화장품
rule: 테스트
induty_codes: ["20423"]
markets: [Y, K]
groups: [브랜드, ODM]
decided_at: "2026-12-02"
members:
  - {ticker: "192820", name: 코스맥스, corp_code: "01009789", induty_code: "20423", group: ODM}
  - {ticker: "051900", name: LG생활건강, corp_code: "00356370", induty_code: "20422", group: 브랜드,
     preferred_tickers: ["051905"], note: "화장품 매출 비중이 커서 포함"}
excluded:
  - {ticker: "002790", name: 아모레퍼시픽홀딩스, reason: 지주회사}
"""


@pytest.fixture
def uni(tmp_path):
    p = tmp_path / "u.yaml"
    p.write_text(YAML, encoding="utf-8")
    return load_universe(p)


def scan(*rows):
    return pd.DataFrame(rows, columns=["stock_code", "corp_name", "corp_cls", "induty_code"])


def test_load(uni):
    assert uni.label == "화장품" and len(uni.members) == 2
    assert uni.members[1].preferred_tickers == ("051905",)
    assert list(uni.frame()["group"]) == ["ODM", "브랜드"]


def test_invalid_group_and_duplicates(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(YAML.replace("group: ODM", "group: 원료"), encoding="utf-8")
    with pytest.raises(ValueError, match="group"):
        load_universe(p)
    p.write_text(YAML.replace('ticker: "002790"', 'ticker: "192820"'), encoding="utf-8")
    with pytest.raises(ValueError, match="모두"):
        load_universe(p)


def test_check_universe_flags_unlisted_rule_matches_and_gone_members(uni):
    s = scan(("192820", "코스맥스", "K", "20423"), ("051900", "LG생활건강", "Y", "20422"),
             ("002790", "아모레퍼시픽홀딩스", "Y", "20423"), ("111111", "새화장품", "K", "20423"),
             ("222222", "코넥스화장품", "N", "20423"))
    checks = {c.name: c for c in check_universe(uni, s)}
    missing = checks["규칙에 맞는데 목록에 없는 종목"]
    assert missing.status == "경고" and "새화장품" in missing.reason and "코넥스" not in missing.reason
    assert checks["규칙 밖 종목의 근거"].status == "통과"  # LG생활건강은 note 있음
    assert checks["스캔에 없는 대상 종목"].status == "통과"
    gone = check_universe(uni, s[s["stock_code"] != "192820"])
    assert [c.status for c in gone if c.name == "스캔에 없는 대상 종목"] == ["실패"]


def test_rule_candidates():
    s = scan(("1", "a", "Y", "20423"), ("2", "b", "N", "20423"), ("3", "c", "K", "204"))
    assert list(rule_candidates(s, ["20423"])["stock_code"]) == ["1"]


def test_project_cosmetics_universe_is_valid():
    u = load_universe("cosmetics")
    assert u.label == "화장품"
    assert set(m.group for m in u.members) <= {"브랜드사", "ODM·OEM", "B2B 소재", "미분류"}
    manual = {m.name for m in u.members if "수기 확인 필요" in m.flags}
    assert manual == {m.name for m in u.members if m.group == "미분류"}
    assert manual == {"에이피알", "라파스", "토니모리", "엔에프씨", "진코스텍"}
    assert all(m.induty_code in u.induty_codes or m.note for m in u.members)
    assert not any("홀딩스" in m.name or "지주" in m.name for m in u.members)


CLS_YAML = """
label: 화장품
induty_codes: ["20423"]
groups: [브랜드사, ODM·OEM, B2B 소재, 미분류]
classification: cls.csv
min_cosmetics_share: 0.5
exceptions: ["051900"]
members:
  - {ticker: "192820", name: 코스맥스, corp_code: "01009789", induty_code: "20423"}
  - {ticker: "051900", name: LG생활건강, corp_code: "00356370", induty_code: "20422", note: 예외}
  - {ticker: "111111", name: 비중미달, corp_code: "00000011", induty_code: "20423"}
  - {ticker: "222222", name: 혼합, corp_code: "00000022", induty_code: "20423"}
"""
CLS_CSV = """ticker,name,rcept_no,group,largest_business,largest_business_share,cosmetics_share,cosmetics_share_basis,evidence,status,note
192820,코스맥스,R1,ODM·OEM,화장품,1.0,1.0,전부,"화장품 | 1,000",확인,
051900,LG생활건강,R2,브랜드사,Beauty,0.369,0.3698,23500/63555,"Beauty(화장품) | 23,500",확인,
111111,비중미달,R3,B2B 소재,원료,0.6,0.4,40%,원료 | 400,확인,
222222,혼합,R4,미분류,패치,0.48,,분리 미기재,패치 | 9,수기 확인 필요,
"""


@pytest.fixture
def cls_uni(tmp_path):
    (tmp_path / "u.yaml").write_text(CLS_YAML, encoding="utf-8")
    (tmp_path / "cls.csv").write_text(CLS_CSV, encoding="utf-8")
    return load_universe(tmp_path / "u.yaml")


def test_classification_sets_groups_flags_and_50pct_exclusion(cls_uni):
    from screener.screening.universe import FLAG_EXCEPTION, FLAG_MANUAL

    m = {x.ticker: x for x in cls_uni.members}
    assert set(m) == {"192820", "051900", "222222"}
    assert m["192820"].group == "ODM·OEM" and m["192820"].flags == ()
    assert m["051900"].flags == (FLAG_EXCEPTION,) and m["051900"].cosmetics_share == pytest.approx(0.3698)
    assert m["222222"].group == "미분류" and m["222222"].flags == (FLAG_MANUAL,) and m["222222"].cosmetics_share is None  # 미확정은 빼지 않음
    ex = {e.ticker: e.reason for e in cls_uni.excluded}
    assert "40.0% < 50%" in ex["111111"]
    assert "예외 포함" in cls_uni.frame().set_index("ticker").at["051900", "flags"]


def test_classification_missing_member_and_bad_values(tmp_path):
    (tmp_path / "u.yaml").write_text(CLS_YAML, encoding="utf-8")
    (tmp_path / "cls.csv").write_text(CLS_CSV.replace("222222,혼합", "333333,혼합"), encoding="utf-8")
    with pytest.raises(ValueError, match="분류 CSV에 없는"):
        load_universe(tmp_path / "u.yaml")
    (tmp_path / "cls.csv").write_text(CLS_CSV.replace(",1.0,1.0,전부", ",1.0,98,전부"), encoding="utf-8")
    with pytest.raises(ValueError, match="소수"):
        load_universe(tmp_path / "u.yaml")
    (tmp_path / "cls.csv").write_text(CLS_CSV.replace('1,000",확인,', '1,000",완료,'), encoding="utf-8")
    with pytest.raises(ValueError, match="status"):
        load_universe(tmp_path / "u.yaml")
    (tmp_path / "cls.csv").write_text(CLS_CSV.replace("192820,코스맥스,R1,ODM·OEM", "192820,코스맥스,R1,미분류"), encoding="utf-8")
    with pytest.raises(ValueError, match="미분류"):
        load_universe(tmp_path / "u.yaml")


def test_check_classification_compares_evidence_with_source(cls_uni):
    from screener.screening.universe import check_classification

    texts = {"R1": "사업부문\n화장품 | 1,000 | 100%", "R2": "Beauty(화장품) | 기초 | 23,500(36.9%)", "R3": "원료 | 400", "R4": None}
    checks = {c.name: c for c in check_classification(cls_uni, texts)}
    assert checks["근거 대조 코스맥스(192820)"].status == "통과"
    assert checks["근거 대조 LG생활건강(051900)"].status == "실패"  # 인용문이 원문과 다름
    assert checks["근거 대조 혼합(222222)"].status == "경고"  # 수기 확인 필요 + 원문 없음
    assert checks["수기 확인 필요"].status == "경고" and "혼합" in checks["수기 확인 필요"].reason
    assert "LG생활건강 37.0%" in checks["예외 포함"].reason
