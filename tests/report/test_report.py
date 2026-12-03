"""HTML 리포트·PNG 생성 테스트."""

from __future__ import annotations

import re

import pytest
import yaml

from screener import sample
from screener.report.__main__ import main
from screener.report.context import build_sample_context, load_thesis
from screener.report.html import render_html


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    return build_sample_context(tmp_path_factory.mktemp("no_thesis"))


@pytest.fixture(scope="module")
def page(ctx) -> str:
    return render_html(ctx, plotly_js="cdn")


def test_headlines_match_mockup(ctx, page):
    assert ctx.headline_screen == (
        "저PBR 12개사 중 3개사만 수익성에 비해 싸다. 8개사는 할인에 이유가 있고 1개사는 적자로 판정하지 않았다"
    )
    assert ctx.headline_company == "가나화학: PBR 0.48배, 정당 PBR 1.14배. 시장은 장기 ROE 5.4%를 가정한다"
    assert ctx.headline_screen in page and ctx.headline_company in page


def test_mockup_numbers_in_page(ctx, page):
    c = ctx.company
    assert round(c["justified_pbr"], 2) == 1.14
    assert round(c["per_normal"], 1) == 4.8 and round(c["per_reported"], 1) == 2.9
    assert round(c["justified_per"], 1) == 11.4
    for s in ("0.72배", "7.8%", "4.36배", "4.61배", "3.92배", "4.28배", "<b>550</b>"):
        assert s in page, s
    # 히트맵 현재 칸(r 9%, g 2%) = 5.36%
    assert ctx.implied_grid.values.loc[0.09, 0.02] == pytest.approx(0.0536)


def test_sample_marked(page):
    assert sample.SAMPLE_NOTE in page


def test_intentional_failure_shown(ctx, page):
    fails = [c for c in ctx.checks if c.status == "실패"]
    assert len(fails) == 1 and "의도적 오류" in fails[0].name
    assert '<span class="tag t-f">실패</span>' in page
    # 잘못된 입력은 평균·선행 PER 표에 들어가지 않음
    assert all("의도적" not in r["source"] for r in ctx.consensus_rows)


def test_peer_basis_and_dupont_in_page(ctx, page):
    assert "비교집단 근거" in page and "업종:화학" in page and "사용 안 함" in page
    assert "ROE 분해 (듀퐁)" in page and "재무레버리지" in page
    assert "ROE (보고)" in page and "ROE (정상)" in page
    # 정상 기준 2025 ROE = 490 / 평균(4,720, 4,900)
    assert ctx.dupont_years_normal[2025].roe == pytest.approx(490 / 4810)
    assert ctx.dupont_years[2025].roe == pytest.approx(820 / 4810)


def test_loss_category_in_page(ctx, page):
    t = ctx.screening.table.set_index("name")
    assert t.loc["파하소재", "verdict"] == "판정 불가(적자)"
    assert '<span class="tag t-l">판정 불가(적자)</span>' in page
    assert "ROE ≤ 0 처리" in page and "판정 불가(적자)" in page


def test_sources_table_marked_not_connected(ctx, page):
    assert "데이터 출처" in page
    assert len(ctx.data_sources) >= 6
    assert all(r["status"] == "미연결(예시 데이터)" for r in ctx.data_sources)
    assert page.count("미연결(예시 데이터)") == len(ctx.data_sources)


def test_consensus_date_fallback_marked(ctx, page):
    assert all(r["date_fallback"] for r in ctx.consensus_rows)  # 예시 입력은 전망 기준일 없음
    assert ctx.consensus_mixed.date_fallback_sources
    assert "(입력일)" in page and "입력일로 대체" in page


def test_thesis_empty_state(ctx, page):
    assert ctx.thesis is None
    assert "투자 논제가 아직 없습니다" in page


def test_thesis_shown_when_file_exists(tmp_path):
    (tmp_path / "S01.yaml").write_text(
        yaml.safe_dump(sample.THESIS_EXAMPLE, allow_unicode=True), encoding="utf-8")
    ctx = build_sample_context(tmp_path)
    html = render_html(ctx, plotly_js="cdn")
    assert sample.THESIS_EXAMPLE["claim"] in html
    assert "판단을 바꿀 조건" in html and "2027-03-31" in html
    (tmp_path / "S02.yaml").write_text("bogus: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_thesis("S02", tmp_path)


def test_cli_writes_html_and_three_pngs(tmp_path, capsys):
    out = tmp_path / "out" / "report.html"
    figs = tmp_path / "figs"
    assert main(["--sample", "--out", str(out), "--figures", str(figs),
                 "--thesis-dir", str(tmp_path / "none")]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>") and "Plotly" in text
    assert len(re.findall(r'class="plotly-graph-div"', text)) == 4
    pngs = sorted(p.name for p in figs.glob("*.png"))
    assert pngs == ["company_multiples.png", "earnings_waterfall.png", "screening_scatter.png"]
    assert all((figs / p).stat().st_size > 10_000 for p in pngs)
    # --sample 없이 실행하면 실데이터 모드: 스크리닝 산출물 폴더가 없으면 멈춘다.
    with pytest.raises(FileNotFoundError):
        main(["--screening-dir", str(tmp_path / "missing"), "--company", "none", "--no-figures"])
