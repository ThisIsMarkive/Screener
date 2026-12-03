"""실행.

- 실데이터: ``python -m screener.report`` → ``output/report_{universe}_{as_of}.html``, ``docs/figures/*.png``.
  입력은 ``config/report.yaml``(스크리닝 산출물 폴더, 기업 페이지 종목). DART 키·시세 캐시가 없으면 받아 온다.
- 예시 데이터: ``python -m screener.report --sample`` → ``output/report.html``, ``output/figures_sample/*.png``.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from screener.report.context import build_sample_context
from screener.report.figures import write_live_pngs, write_pngs
from screener.report.html import render_html


def _build_live(screening_dir: str, company: str | None):
    from screener.data.dart.client import DartClient
    from screener.report.company import CostInputs, build_company_analysis, collect_company_inputs
    from screener.report.live import build_live_context, load_screening_output
    from screener.screening.universe import load_universe

    out = load_screening_output(screening_dir)
    a = out.assumptions
    uni = load_universe(a["universe"])
    analysis = None
    if company:
        member = next((m for m in uni.members if m.ticker == company), None)
        if member is None:
            raise SystemExit(f"기업 페이지 종목 {company}이 대상 목록에 없음")
        coe = a["cost_of_equity"]
        costs = CostInputs(
            risk_free=float(coe["risk_free"]["value"]), risk_free_source=f"{coe['risk_free']['source_name']}, {coe['risk_free']['as_of']}",
            erp=float(coe["equity_risk_premium"]["value"]),
            erp_source=f"{coe['equity_risk_premium']['source_name']}, {coe['equity_risk_premium']['as_of']}",
            g=float(a["g"]["value"]), g_source=f"{a['g']['source_name']}, {a['g']['as_of']}",
            screening_r=float(coe["r"]), screening_beta=float(coe.get("beta", 1.0)),
        )
        inputs = collect_company_inputs(DartClient(), member.corp_code, member.ticker, date.fromisoformat(a["as_of"]))
        row = out.table.set_index("ticker").loc[company].to_dict()
        snap = Path("data/cache/snapshots") / a["as_of"] / f"{a['universe']}_fy{a['fiscal_year']}_snapshot.csv"
        if snap.exists():  # 주식 수 열은 스냅샷에만 있다
            import pandas as pd

            s = pd.read_csv(snap, dtype={"ticker": str}).set_index("ticker")
            row.update({k: v for k, v in s.loc[company].to_dict().items() if k not in row or pd.isna(row.get(k))})
        analysis = build_company_analysis(
            statements=inputs.statements, snapshot_row=row, notes=inputs.notes, notes_checks=inputs.notes_checks,
            beta=inputs.beta, beta_source=inputs.beta_source, costs=costs,
        )
    return build_live_context(out, universe=uni, company=analysis)


def main(argv: list[str] | None = None) -> int:
    """명령행 진입점."""
    p = argparse.ArgumentParser(prog="python -m screener.report", description="스크리닝 HTML 리포트 생성")
    p.add_argument("--sample", action="store_true", help="예시 데이터로 생성")
    p.add_argument("--screening-dir", help="스크리닝 산출물 폴더(기본: config/report.yaml)")
    p.add_argument("--company", help="기업 페이지 종목코드(기본: config/report.yaml, 'none'이면 생략)")
    p.add_argument("--out", help="HTML 출력 경로")
    p.add_argument("--figures", help="PNG 폴더(실데이터 기본 docs/figures, 예시 기본 output/figures_sample)")
    p.add_argument("--no-figures", action="store_true", help="PNG 생성 생략")
    p.add_argument("--plotly-js", choices=["inline", "cdn"], default="inline",
                   help="plotly.js를 파일에 넣을지(inline) CDN에서 불러올지")
    p.add_argument("--thesis-dir", default="data/private/thesis", help="투자 논제 YAML 폴더(예시 모드)")
    args = p.parse_args(argv)

    if args.sample:
        ctx = build_sample_context(args.thesis_dir)
        html = render_html(ctx, args.plotly_js)
        out = Path(args.out or "output/report.html")
        figures = args.figures or "output/figures_sample"
        writer = write_pngs
    else:
        from screener.report.live import load_report_config
        from screener.report.live_html import render_live_html

        cfg = load_report_config()
        company = args.company or cfg.get("company")
        company = None if company in (None, "", "none") else str(company)
        ctx = _build_live(args.screening_dir or cfg["screening_dir"], company)
        html = render_live_html(ctx, args.plotly_js)
        a = ctx.assumptions
        out = Path(args.out or f"output/report_{a['universe']}_{a['as_of']}.html")
        figures = args.figures or "docs/figures"
        writer = write_live_pngs
        s = {k: sum(c.status == k for c in ctx.checks) for k in ("통과", "경고", "실패")}
        print(ctx.headline_screen)
        if ctx.breakeven:
            print(ctx.breakeven.sentence())
        if ctx.company:
            print(ctx.company.headline)
        print(f"검증: 통과 {s['통과']} · 경고 {s['경고']} · 실패 {s['실패']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"HTML: {out}")
    if not args.no_figures:
        for path in writer(ctx, figures):
            print(f"PNG:  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
