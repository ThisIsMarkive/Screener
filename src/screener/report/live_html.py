"""실데이터 HTML 리포트. 표·그래프 도구는 html.py와 같이 쓴다.

예시 데이터 리포트(html.render_html)와 달리:
- 산점도 축 범위를 데이터에 맞추고, 범위 밖 종목은 가장자리에 값과 함께 표시한다.
- 그룹(점 모양), "예외 포함"·"미분류"·"수기 확인 필요" 표시를 그대로 보인다.
- 기업 페이지는 엔진 예시: 모든 수치 아래에 출처·기준일을 적고 DCF 기본 가정 문구를 둔다.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from screener.report.company import CompanyAnalysis
from screener.report.html import (
    ACC,
    CSS,
    EOK,
    G1,
    G2,
    LINE,
    MUT,
    _div,
    _layout,
    _table,
    _tag,
    checks_table,
    e,
    eok,
    pct,
    sources_table,
)
from screener.report.live import LiveReportContext
from screener.screening.classify import VERDICT_CANDIDATE, VERDICT_EXCLUDED, VERDICT_LOSS, VERDICT_WATCH
from screener.screening.universe import GROUP_UNCLASSIFIED

SYMBOLS = (("circle", "●"), ("square", "■"), ("diamond", "◆"), ("cross", "✚"), ("x", "✕"), ("star", "★"))
"""그룹 모양: 대상 목록(config/universe)의 그룹 순서대로 배정한다. 미분류는 항상 ▲."""
UNCLASSIFIED_SYMBOL = ("triangle-up", "▲")


def group_symbols(groups: tuple[str, ...]) -> dict[str, tuple[str, str]]:
    """그룹 → (plotly 모양, 글자 기호)."""
    named = [gname for gname in groups if gname != GROUP_UNCLASSIFIED]
    out = {gname: SYMBOLS[i % len(SYMBOLS)] for i, gname in enumerate(named)}
    out[GROUP_UNCLASSIFIED] = UNCLASSIFIED_SYMBOL
    return out
VERDICT_COLOR = {
    VERDICT_CANDIDATE: ACC, VERDICT_WATCH: G2, VERDICT_EXCLUDED: "white", VERDICT_LOSS: MUT, "중앙값 이상": LINE,
}
VERDICT_ORDER = {VERDICT_CANDIDATE: 0, VERDICT_WATCH: 1, VERDICT_EXCLUDED: 2, VERDICT_LOSS: 3, "중앙값 이상": 4}
LIVE_CSS = CSS + """
.src{font-size:12px;color:var(--mut);margin-top:8px;line-height:1.45}.src b{font-weight:500;color:var(--ink)}
.disc{margin:14px 0;padding:10px 14px;border:1px solid #ffd8a8;background:#fff4e6;border-radius:8px;font-size:14px}
.flag{display:inline-block;font-size:11px;padding:1px 6px;margin:1px 2px 1px 0;border-radius:4px;background:#fff4e6;border:1px solid #ffd8a8;white-space:nowrap}
.flag.u{background:var(--soft);border-color:var(--line)}
td.cur{outline:2px solid var(--ink);outline-offset:-2px}
details summary{cursor:pointer;color:var(--g1);font-size:14px}
"""


def _x(v: float | None, d: int = 2) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{d}f}배"


def _flags(text: str, group: str = "") -> str:
    out = [f'<span class="flag">{e(f)}</span>' for f in (text or "").split("; ") if f]
    if group == GROUP_UNCLASSIFIED:
        out.insert(0, f'<span class="flag u">{e(GROUP_UNCLASSIFIED)}</span>')
    return "".join(out)


def _src(label: str, text: str) -> str:
    return f'<p class="src"><b>{e(label)}</b> {e(text)}</p>'


# --- 그래프 -----------------------------------------------------------------

def fig_scatter(ctx: LiveReportContext) -> go.Figure:
    """ROE–PBR 산점도. 색은 판정, 모양은 그룹. PBR이 축 상한을 넘는 종목은 위 가장자리에 값과 함께."""
    cap = ctx.pbr_axis_cap
    sym = group_symbols(ctx.groups)
    t = ctx.screening.table
    t = t[t["roe"].notna() & t["pbr"].notna()]
    r, g = ctx.r, ctx.g
    x_lo = min(-0.05, float(t["roe"].min()) - 0.03)
    x_hi = max(0.25, float(t["roe"].max()) + 0.05)
    fig = go.Figure()
    xs = np.linspace(g + 1e-4, x_hi, 300)
    jp = (xs - g) / (r - g)
    keep = jp <= cap
    fig.add_trace(go.Scatter(x=xs[keep] * 100, y=jp[keep], mode="lines", line=dict(color=G1, width=2.5),
                             name="정당 PBR", hoverinfo="skip"))
    b0, b1 = ctx.regression
    rx = np.array([x_lo, x_hi])
    fig.add_trace(go.Scatter(x=rx * 100, y=b0 + b1 * rx, mode="lines", line=dict(color=MUT, dash="dash", width=1),
                             name="회귀선(전체)", hoverinfo="skip"))
    med = float(t["peer_median_pbr"].iloc[0])
    fig.add_hline(y=med, line=dict(color=G2, width=1), annotation_text=f"업종 중앙 PBR {med:.2f}",
                  annotation_position="bottom right")
    for verdict in sorted(t["verdict"].unique(), key=lambda v: VERDICT_ORDER.get(v, 9)):
        sub = t[t["verdict"] == verdict]
        over = sub["pbr"] > cap
        y = np.where(over, cap * 0.97, sub["pbr"])
        labels = [
            (f"{n} {p:.1f}배↑" if o else n) if (o or f or gr == GROUP_UNCLASSIFIED or tk == _company_ticker(ctx)) else ""
            for n, p, o, f, gr, tk in zip(sub["name"], sub["pbr"], over, sub["universe_flags"], sub["group"],
                                          sub["ticker"])
        ]
        fig.add_trace(go.Scatter(
            x=sub["roe"] * 100, y=y, mode="markers+text", name=verdict,
            marker=dict(color=VERDICT_COLOR.get(verdict, LINE), size=11,
                        symbol=[sym.get(gr, SYMBOLS[0])[0] for gr in sub["group"]],
                        line=dict(color=MUT if verdict in (VERDICT_EXCLUDED, "중앙값 이상") else "white", width=1)),
            text=labels, textposition=["bottom left" if o else "top center" for o in over], textfont=dict(color=MUT, size=11),
            customdata=np.c_[sub["name"], sub["group"], sub["verdict"], sub["pbr"], sub["universe_flags"]],
            hovertemplate=("%{customdata[0]} (%{customdata[1]})<br>ROE %{x:.1f}%<br>PBR %{customdata[3]:.2f}배"
                           "<br>%{customdata[2]}<br>%{customdata[4]}<extra></extra>"),
        ))
    return _layout(fig, 500, xaxis=dict(title=f"ROE (지배주주, FY{ctx.fiscal_year}, 평균 자본)", ticksuffix="%",
                                        range=[x_lo * 100, x_hi * 100]),
                   yaxis=dict(title="PBR (배)", range=[0, cap]))


def _company_ticker(ctx: LiveReportContext) -> str:
    return ctx.company.ticker if ctx.company else ""


def fig_multiples(c: CompanyAnalysis) -> go.Figure:
    items = [("PBR 실제", c.pbr, ACC), ("PBR 정당", c.justified_pbr, G1)]
    if c.per is not None:
        items += [("PER 실제", c.per, ACC), ("PER 정당", c.justified_per, G1)]
    fig = go.Figure(go.Bar(
        y=[i[0] for i in items][::-1], x=[i[1] for i in items][::-1], orientation="h",
        marker_color=[i[2] for i in items][::-1], text=[f"{i[1]:.2f}배" for i in items][::-1],
        textposition="outside", hovertemplate="%{y}: %{x:.2f}배<extra></extra>",
    ))
    return _layout(fig, 240, margin=dict(l=80, r=40, t=10, b=30),
                   xaxis=dict(range=[0, max(i[1] for i in items) * 1.25], showticklabels=False))


def fig_implied_heatmap(c: CompanyAnalysis, r: float, g: float) -> go.Figure:
    v = c.implied_grid.values
    z = v.to_numpy() * 100
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"g {x * 100:.0f}%" for x in v.columns], y=[f"r {i * 100:.2f}%" for i in v.index],
        text=[[f"{x:.1f}%" if np.isfinite(x) else "—" for x in row] for row in z], texttemplate="%{text}",
        colorscale=[[0, "#f2f6f3"], [1, G1]], showscale=False, hovertemplate="%{y}, %{x}: %{text}<extra></extra>",
    ))
    ri = int(np.argmin([abs(i - r) for i in v.index]))
    gi = int(np.argmin([abs(j - g) for j in v.columns]))
    fig.add_shape(type="rect", x0=gi - 0.5, x1=gi + 0.5, y0=ri - 0.5, y1=ri + 0.5, line=dict(color="#141a17", width=2))
    return _layout(fig, 260, margin=dict(l=70, r=8, t=8, b=32), yaxis=dict(autorange="reversed"))


def fig_dcf_bridge(c: CompanyAnalysis) -> go.Figure:
    d = c.dcf
    x = d.inputs
    steps = [("예측기간 FCF 현재가치", d.pv_fcf, "relative"), ("잔존가치 현재가치", d.pv_continuing_value, "relative"),
             ("기업가치", d.enterprise_value, "total"), ("+ 비영업자산", x.nonoperating_assets, "relative"),
             ("− 이자부부채", -x.net_debt, "relative"), ("− 비지배지분", -x.minority_interest, "relative"),
             ("주주가치", d.equity_value, "total")]
    fig = go.Figure(go.Waterfall(
        x=[s[0] for s in steps], y=[s[1] / EOK for s in steps], measure=[s[2] for s in steps],
        text=[f"{s[1] / EOK:,.0f}" for s in steps], textposition="outside",
        decreasing=dict(marker_color=ACC), increasing=dict(marker_color=G2), totals=dict(marker_color=G1),
        connector=dict(line=dict(color=LINE)),
    ))
    fig.add_hline(y=c.market_cap / EOK, line=dict(color=MUT, dash="dot"),
                  annotation_text=f"시가총액 {c.market_cap / EOK:,.0f}억", annotation_position="top left")
    top = max(d.enterprise_value + x.nonoperating_assets, c.market_cap) / EOK
    return _layout(fig, 320, yaxis=dict(title=None, ticksuffix="억", range=[0, top * 1.15]))


# --- 표 ---------------------------------------------------------------------

def screening_table(ctx: LiveReportContext) -> str:
    t = ctx.screening.table.copy()
    t["_o"] = t["verdict"].map(VERDICT_ORDER).fillna(9)
    t = t.sort_values(["_o", "pbr"], na_position="last")
    rows = []
    for r in t.itertuples():
        jp = r.justified_pbr if isinstance(r.justified_pbr, float) and r.justified_pbr > 0 else None
        ratio = f"{round(r.ratio * 100)}%" if isinstance(r.ratio, float) and math.isfinite(r.ratio) else "—"
        rows.append([f"{e(r.name)}<br>{_flags(r.universe_flags, r.group)}", e(r.group), pct(r.roe), _x(r.pbr),
                     _x(jp), ratio, _tag(r.verdict), e(r.reason)])
    return _table(["기업", "그룹", "ROE", "PBR", "정당 PBR", "실제/정당", "판정", "이유"], rows,
                  [False, False, True, True, True, True, False, False])


def group_table(ctx: LiveReportContext) -> str:
    gm = ctx.group_medians
    vcols = [c for c in gm.columns if c.startswith("n_") and c not in ("n_members", "n_valid", "n_per")]
    rows = []
    for _, r in gm.iterrows():
        counts = ", ".join(f"{c[2:]} {int(r[c])}" for c in vcols if r[c])
        note = " ※ 표본 1개" if r["n_valid"] == 1 else ""
        name = str(r["group"])
        rows.append([f"<b>{e(name)}</b>" if name == "전체" else e(name), str(int(r["n_members"])),
                     str(int(r["n_valid"])), _x(r["median_pbr"]), pct(r["median_roe"]), _x(r["median_per"]),
                     e(counts) + note])
    skipped = gm.attrs.get("skipped", {})
    note = "".join(f'<p class="small mut">※ {e(k)} {v}개사는 그룹 중앙값에서 빼고 전체 판정·전체 중앙값에는 넣었습니다.</p>'
                   for k, v in skipped.items())
    return _table(["그룹", "대상", "유효", "중앙 PBR", "중앙 ROE", "중앙 PER", "판정 건수"], rows,
                  [False, True, True, True, True, True, False]) + note


def grid_table(ctx: LiveReportContext) -> str:
    """r × g 판정 분포(결론의 할인율 민감성)."""
    v = ctx.verdict_grid
    short = {VERDICT_CANDIDATE: "후보", VERDICT_WATCH: "관찰", VERDICT_EXCLUDED: "제외"}
    head = ["r \\ g"] + [f"{g * 100:.0f}%" for g in v.columns]
    body = []
    for r_ in v.index:
        cells = [f"{r_ * 100:.2f}%"]
        for g_ in v.columns:
            c = v.at[r_, g_]
            if c is None:
                cells.append("—")
                continue
            txt = " · ".join(f"{short[k]} {c.get(k, 0)}" for k in short)
            cur = math.isclose(r_, ctx.r, abs_tol=1e-9) and math.isclose(g_, ctx.g, abs_tol=1e-9)
            cells.append(("<!--cur-->" if cur else "") + txt)
        body.append(cells)
    th = "".join(f'<th class="n">{e(h)}</th>' for h in head)
    rows = "".join("<tr>" + "".join(
        f'<td class="n{" cur" if c.startswith("<!--cur-->") else ""}">{c.replace("<!--cur-->", "")}</td>'
        for c in row) + "</tr>" for row in body)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{rows}</tbody></table></div>'


def peer_table(ctx: LiveReportContext) -> str:
    rows = []
    for grp in ctx.screening.peer_groups.values():
        fb = "; ".join(" → ".join(p) for p in grp.fallback_paths.values()) or "사용 안 함"
        excl = ", ".join(f"{k}({v})" for k, v in grp.excluded.items()) or "없음"
        q, rq = grp.pbr_quantiles, grp.roe_quantiles
        rows.append([e(grp.key), str(grp.n), f"{q['q25']:.2f} / {q['q50']:.2f} / {q['q75']:.2f}",
                     f"{pct(rq['q25'])} / {pct(rq['q50'])} / {pct(rq['q75'])}", e(excl), e(fb)])
    return _table(["비교집단", "표본 수", "PBR 25/50/75%", "ROE 25/50/75%", "통계 제외 종목", "대체 규칙"], rows,
                  [False, True, True, True, False, False])


def excluded_table(ctx: LiveReportContext) -> str:
    rows = [[e(x["name"]), e(x["ticker"]), e(x["reason"])] for x in ctx.excluded]
    return _table(["기업", "종목코드", "대상에서 뺀 이유"], rows, [False, False, False])


def classification_table(ctx: LiveReportContext) -> str:
    c = ctx.classification
    if c.empty:
        return '<p class="mut">분류 표 없음</p>'
    uflags = ctx.screening.table.set_index("ticker")["universe_flags"].to_dict()
    rows = []
    for r in c.itertuples():
        share = f"{float(r.cosmetics_share) * 100:.1f}%" if str(r.cosmetics_share).strip() else "—"
        rows.append([f"{e(r.name)}<br>{_flags(uflags.get(r.ticker, ''), r.group)}", e(r.group), e(str(r.largest_business)), share, e(str(r.cosmetics_share_basis)),
                     f'<details><summary>인용</summary><span class="small">{e(str(r.evidence))}</span></details>',
                     e(str(r.rcept_no)), e(r.status), e(str(r.note))])
    return _table(["기업", "그룹", "최대 매출 사업", "화장품 비중", "비중 근거", "원문 인용", "접수번호", "상태", "비고"],
                  rows, [False, False, False, True, False, False, False, False, False])


def _won(v: float | None) -> str:
    return "—" if v is None else f"{v / EOK:,.0f}억"


def roic_table(c: CompanyAnalysis) -> str:
    b, en = c.ic_begin, c.ic_end
    labels = {"short_term_borrowings": "단기차입금(유동성장기 포함)", "long_term_borrowings": "장기차입금",
              "bonds": "사채", "lease_liabilities": "리스부채", "redeemable_preferred_liability": "상환전환우선주부채",
              **c.item_labels}
    rows = [["자본총계(비지배 포함)", _won(b.equity), _won(en.equity)]]
    for k in labels:
        if k in en.debt or k in b.debt:
            rows.append([f"+ {labels[k]}", _won(b.debt.get(k)), _won(en.debt.get(k))])
    for k in labels:
        if k in en.nonoperating or k in b.nonoperating:
            rows.append([f"− {labels[k]}", _won(b.nonoperating.get(k)), _won(en.nonoperating.get(k))])
    for k in labels:
        if k in en.operating_assets_kept or k in b.operating_assets_kept:
            rows.append([f'<span class="small">(영업자산으로 차감 안 함) {labels[k]}</span>',
                         _won(b.operating_assets_kept.get(k)), _won(en.operating_assets_kept.get(k))])
    rows.append(["<b>투하자본</b>", f"<b>{_won(b.value)}</b>", f"<b>{_won(en.value)}</b>"])
    n = c.nopat
    tail = [["영업이익", "", _won(n.operating_income)],
            [f"NOPAT (세율 {n.tax.rate:.1%}, {'유효' if n.tax.method == 'effective' else n.tax.method})", "",
             _won(n.value)],
            ["<b>ROIC</b> (NOPAT ÷ 평균 투하자본)", "", f"<b>{pct(c.roic.value)}</b>"]]
    return _table(["항목", f"FY{c.fiscal_year - 1} 말", f"FY{c.fiscal_year} 말"], rows + tail, [False, True, True])


def wacc_table(c: CompanyAnalysis) -> str:
    w = c.wacc
    rows = [["무위험금리", pct(c.costs.risk_free, 2)],
            ["회귀 베타(참고)", f"{c.beta.beta:.2f} (R² {c.beta.r_squared:.2f}, 표준오차 {c.beta.stderr:.2f})"],
            ["적용 베타", f"{c.beta_used:.2f}"], ["주식위험프리미엄", pct(c.costs.erp, 1)],
            ["자기자본비용 ke", pct(w.cost_of_equity, 2)],
            ["세전 타인자본비용", pct(c.cost_of_debt_pretax, 2) if c.cost_of_debt_pretax is not None else "—"],
            ["세후 타인자본비용", pct(w.after_tax_cost_of_debt, 2) if w.after_tax_cost_of_debt is not None else "—"],
            ["이자부부채 / 순차입금", f"{_won(c.total_debt)} / {_won(c.net_debt)}"],
            ["가중치 자기자본 : 타인자본", f"{w.weight_equity:.1%} : {w.weight_debt:.1%}"],
            ["<b>WACC</b>", f"<b>{pct(w.value, 2)}</b>"]]
    return _table(["항목", "값"], rows, [False, True])


def dcf_summary(c: CompanyAnalysis) -> str:
    d = c.dcf
    x = d.inputs
    summary = [["예측기간 FCF 현재가치", _won(d.pv_fcf)], ["잔존가치 현재가치", _won(d.pv_continuing_value)],
               ["<b>기업가치</b> (EP 방식과 일치)", f"<b>{_won(d.enterprise_value)}</b>"],
               ["+ 비영업자산", _won(x.nonoperating_assets)], ["− 이자부부채", _won(x.net_debt)],
               ["− 비지배지분", _won(x.minority_interest)], ["<b>주주가치</b>", f"<b>{_won(d.equity_value)}</b>"],
               ["주식 수", f"{c.shares:,.0f}주"],
               ["주당가치(기본 가정 결과, 목표주가 아님)", f"{d.per_share:,.0f}원" if d.per_share else "—"],
               ["참고: 기준일 시가총액 / 종가", f"{_won(c.market_cap)} / {c.price:,.0f}원"],
               ["잔존가치 비중", f"{d.continuing_value_share:.1%}"]]
    return _table(["항목", "값"], summary, [False, True])


def dcf_details(c: CompanyAnalysis) -> str:
    d = c.dcf
    yrs = [[f"+{int(r.year)}년", _won(r.revenue), _won(r.ebit), _won(r.nopat), _won(r.invested_capital),
            _won(r.fcf), pct(r.roic), _won(r.pv_fcf)] for r in d.years.itertuples()]
    s = c.dcf_sensitivity.values
    head = ["WACC \\ g"] + [f"{g * 100:.0f}%" for g in s.columns]
    body = []
    for w_ in s.index:
        row = [f"{w_ * 100:.2f}%"]
        for g_ in s.columns:
            v = s.at[w_, g_]
            cur = math.isclose(w_, c.wacc.value, abs_tol=1e-6) and math.isclose(g_, c.costs.g, abs_tol=1e-9)
            row.append(("<b>" if cur else "") + (f"{v:,.0f}원" if np.isfinite(v) else "—") + ("</b>" if cur else ""))
        body.append(row)
    return ("<h4 style=\"margin-top:14px\">연도별 예측(기본 가정)</h4>"
            + _table(["연도", "매출", "영업이익", "NOPAT", "투하자본", "FCF", "ROIC", "FCF 현재가치"], yrs,
                     [False] + [True] * 7)
            + "<h4 style=\"margin-top:14px\">주당가치 민감도 (WACC × 잔존 g, 칸마다 RONIC = WACC)</h4>"
            + _table(head, body, [False] + [True] * len(s.columns))
            + '<p class="small mut">RONIC = WACC이면 잔존 기간 성장은 가치를 만들지 않으므로 g가 바뀌어도 주당가치가 거의 같습니다. '
              "가치는 할인율과 기준연도 수익성(영업이익률·투하자본회전율)에 좌우됩니다.</p>")


def five_year_table(c: CompanyAnalysis) -> str:
    rows = [[str(r.year), eok(r.revenue), eok(r.operating_income), pct(r.operating_margin), eok(r.net_income_owner),
             eok(r.equity_owner), pct(r.roe), e(f"{r.consolidation} · {r.filed_at}")] for r in c.five_year.itertuples()]
    return _table(["연도", "매출", "영업이익", "영업이익률", "지배주주 순이익", "지배주주 자본", "ROE", "기준·공시일"], rows,
                  [False, True, True, True, True, True, True, False])


def dupont_table(c: CompanyAnalysis) -> str:
    d, ch = c.dupont_years, c.dupont_change
    y0, y1 = sorted(d)
    rows = [["순이익률", pct(d[y0].margin), pct(d[y1].margin), f"{ch.contributions['margin'] * 100:+.2f}%p"],
            ["자산회전율", f"{d[y0].turnover:.3f}회", f"{d[y1].turnover:.3f}회",
             f"{ch.contributions['turnover'] * 100:+.2f}%p"],
            ["재무레버리지", f"{d[y0].leverage:.2f}배", f"{d[y1].leverage:.2f}배",
             f"{ch.contributions['leverage'] * 100:+.2f}%p"],
            ["<b>ROE</b>", f"<b>{pct(d[y0].roe)}</b>", f"<b>{pct(d[y1].roe)}</b>", f"<b>{ch.delta_roe * 100:+.2f}%p</b>"]]
    warn = sorted({w for r in d.values() for w in r.warnings})
    note = "".join(f'<p class="small warn">⚠ {e(w)}</p>' for w in warn)
    return _table(["요소", str(y0), str(y1), "ROE 변화 기여"], rows, [False, True, True, True]) + note


# --- 페이지 -----------------------------------------------------------------

def _company_section(ctx: LiveReportContext) -> str:
    c = ctx.company
    if c is None:
        return ""
    p = c.provenance
    disclaimer = c.rules.dcf.disclaimer if c.rules else p["dcf"].split(".")[0]
    return f"""<section class="band"><div class="wrap">
  <div class="sec">② 기업 밸류에이션 <span class="mut small">{e(c.name)} · {e(c.group)} · 시가총액 {eok(c.market_cap)}억 원 · 종가 {c.price:,.0f}원({e(c.price_date)})</span></div>
  <h2>{e(c.headline)}</h2>
  <div class="disc"><b>{e(disclaimer)}.</b> 이 페이지는 엔진 기능(정당 배수, ROIC·WACC·DCF, 민감도)을 실데이터로 보여 주는 예시입니다. 투자 논제와 회사별 전망 입력은 추후 기업 리포트에서 다룹니다.</div>
  {_src("시가총액·종가", p["market_cap"])}
  <div class="grid2">
    <div class="card"><h3>실제 배수와 정당 배수</h3>{_div(fig_multiples(c))}
      <div class="callout">현재 PBR {c.pbr:.2f}배가 정당하려면 장기 ROE가 {pct(c.implied_roe)}여야 합니다(r {pct(ctx.r, 2)}, g {pct(ctx.g, 0)}). FY{c.fiscal_year} ROE는 {pct(c.roe)}입니다.</div>
      {_src("ROE·PBR", p["roe_pbr"])}{_src("정당 배수", p["justified"])}</div>
    <div class="card"><h3>시장이 가정한 장기 ROE (r × g)</h3>{_div(fig_implied_heatmap(c, ctx.r, ctx.g))}
      <p class="small mut">현재 PBR이 정당하려면 필요한 장기 ROE = g + PBR × (r − g). 테두리 칸이 현재 가정입니다. 할인율이 1%p 바뀔 때마다 필요 ROE가 PBR배만큼 움직입니다.</p>
      {_src("입력", p["justified"])}</div>
    <div class="card"><h3>ROIC와 투하자본</h3>{roic_table(c)}
      {_src("NOPAT", p["nopat"])}{_src("투하자본", p["invested_capital"])}</div>
    <div class="card"><h3>WACC</h3>{wacc_table(c)}
      {_src("베타", p["beta"])}{_src("WACC", p["wacc"])}</div>
  </div>
  <div class="card" style="margin-top:24px"><h3>DCF (기본 가정)</h3>
    <div class="disc">{e(p["dcf"])}</div>
    <div class="grid2"><div>{_div(fig_dcf_bridge(c))}</div><div><h4>가치 구성</h4>{dcf_summary(c)}</div></div>
    {dcf_details(c)}
    {_src("가정", p["dcf"])}{_src("WACC", p["wacc"])}{_src("주식 수", p["shares"])}</div>
  <h3 style="margin-top:24px">5년 실적 (억 원)</h3>{five_year_table(c)}{_src("출처", p["five_year"])}
  <h3 style="margin-top:24px">ROE 분해 (듀퐁)</h3>{dupont_table(c)}{_src("출처", p["dupont"])}
  <p class="small mut">ROE는 지배주주 순이익 ÷ 평균 지배주주 자본입니다. 일회성 손익 정상화는 아직 구현하지 않아 보고 이익 기준입니다.</p>
  <div class="grid2">
    <div class="card"><h3>이익 정상화</h3><p class="mut">일회성 손익 자동 표시·정상화는 추후 작업입니다. 이 페이지의 ROE·PER·DCF는 보고 이익 기준입니다.</p></div>
    <div class="card"><h3>투자 논제</h3><p class="mut">투자 논제는 추후 기업 분석 리포트에서 작성합니다. 주장, 지지 근거, 반대 근거, 판단을 바꿀 조건, 다음 확인일을 기록하는 칸입니다.</p></div>
  </div>
</div></section>"""


def scope_html(ctx: LiveReportContext) -> str:
    """업종 관련 매출 범위(대상 목록 설정의 revenue_scope)."""
    sc = ctx.revenue_scope or {}
    if not sc:
        return ""
    rule = f"관련 매출 비중 {ctx.min_share:.0%} 미만은 제외(예외 포함 표시 회사 제외). " if ctx.min_share is not None else ""
    return (f'<p class="small">{e(rule)}<b>포함</b> {e(", ".join(sc.get("include", [])))} · '
            f'<b>제외</b> {e(", ".join(sc.get("exclude", [])))}. {e(str(sc.get("mixed", "")))}</p>')


def render_live_html(ctx: LiveReportContext, plotly_js: Literal["inline", "cdn"] = "inline") -> str:
    """실데이터 리포트 HTML 문자열."""
    a = ctx.assumptions
    coe = a["cost_of_equity"]
    rf, erp, g = coe["risk_free"], coe["equity_risk_premium"], a["g"]
    t = ctx.screening.table
    counts = ctx.screening.counts()
    grp = next(iter(ctx.screening.peer_groups.values()))
    low_n = int(t["below_median"].sum())
    kpis = [("업종 중앙 PBR", f"{grp.pbr_quantiles['q50']:.2f}배"), ("업종 중앙 ROE", pct(grp.roe_quantiles["q50"])),
            ("저PBR 기업", f"{low_n}개"), ("후보", f"{counts.get(VERDICT_CANDIDATE, 0)}개"),
            ("제외", f"{counts.get(VERDICT_EXCLUDED, 0)}개"), ("판정 불가(적자)", f"{counts.get(VERDICT_LOSS, 0)}개")]
    kpi_html = "".join(f'<div class="kpi"><span>{k}</span><b>{v}</b></div>' for k, v in kpis)
    present = set(t["group"])
    legend = " ".join(f"{ch} {e(gname)}" for gname, (_, ch) in group_symbols(ctx.groups).items() if gname in present)
    cfg = ctx.screening.config
    js = (f"<script>{get_plotlyjs()}</script>" if plotly_js == "inline"
          else '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>')
    compare = a.get("compare_r") or {}
    cmp_txt = ""
    if compare:
        base, other = compare["counts"]["base"], compare["counts"]["other"]
        same = base == other
        cmp_txt = (f'<p class="small mut">비교 r {compare["r"]:.0%}로 다시 판정해도 분포가 '
                   f'{"같습니다" if same else "달라집니다"}: ' + ", ".join(f"{k} {v}" for k, v in other.items()) + ".</p>")

    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(ctx.title)}</title><style>{LIVE_CSS}</style>{js}</head>
<body>
<header class="band"><div class="wrap">
  <h1>{e(ctx.title)}</h1>
  <div class="meta"><span>기준일 <b>{e(ctx.as_of)}</b></span><span>모집단 <b>{len(t)}개사</b></span>
  <span>재무 <b>{e(ctx.basis_period)}, 지배주주</b></span><span>주가 <b>FinanceDataReader 종가</b></span>
  <span>생성 <b>python -m screener.report</b></span></div>
</div></header>
<div class="assume"><div class="wrap">
  <span><b>가정</b></span>
  <span>r <b>{pct(ctx.r, 2)}</b> = 무위험금리 {rf['value']:.3%}({e(str(rf['source_name']))}, {e(str(rf['as_of']))}) + {coe.get('beta', 1):g} × ERP {erp['value']:.1%}({e(str(erp['source_name']))}, {e(str(erp['as_of']))})</span>
  <span>g <b>{pct(ctx.g, 0)}</b>({e(str(g['source_name']))})</span>
  <span>후보 실제/정당 &lt; {cfg.candidate_ratio:.0%}, 제외 ≥ {cfg.justified_ratio:.0%}, 최소 비교 표본 {cfg.min_peers}개사</span>
</div></div>
<main>
<section class="band"><div class="wrap">
  <div class="sec">① 업종 스크리닝</div>
  <h2>{e(ctx.headline_screen)}</h2>
  {f'<p class="callout" style="margin:0 0 12px">{e(ctx.breakeven.sentence())}.</p>' if ctx.breakeven else ""}
  <p class="mut" style="margin:0">업종 중앙값보다 PBR이 낮은 기업을 고른 뒤 정당 PBR = (ROE − g) / (r − g)과 비교해 할인이 정당한지 판정했습니다. 판정은 대상 전체를 한 비교집단으로 하고, 그룹별 중앙값은 참고로 보입니다.</p>
  <div class="kpis">{kpi_html}</div>
  {_div(fig_scatter(ctx))}
  <p class="small mut">색: 주황 후보 · 연초록 관찰 · 빈 칸 제외 · 회색 판정 불가(적자) · 옅은 회색 중앙값 이상. 모양: {legend}. PBR {ctx.pbr_axis_cap:g}배를 넘는 종목은 위 가장자리에 실제 값과 함께 표시. 이름은 표시가 있는 종목과 기업 페이지 종목만 적었습니다(마우스를 올리면 모두 보입니다).</p>
  <h3 style="margin-top:24px">판정 표 (전체 {len(t)}개사)</h3>
  {screening_table(ctx)}
  <h3 style="margin-top:24px">그룹별 중앙값</h3>
  {group_table(ctx)}
  <h3 style="margin-top:24px">할인율에 따른 판정 분포 (r × g)</h3>
  <p class="small mut">테두리 칸이 현재 가정입니다. 데이터·임계값은 같고 r·g만 바꿔 다시 판정했습니다.</p>
  {grid_table(ctx)}
  {cmp_txt}
  <h3 style="margin-top:24px">비교집단 근거</h3>
  {peer_table(ctx)}
  <h3 style="margin-top:24px">대상에서 뺀 회사</h3>
  {excluded_table(ctx)}
  <details style="margin-top:16px"><summary>대상 분류와 {e(ctx.sector)} 관련 매출 비중 근거 (사업보고서 '주요 제품' 절)</summary>
  {scope_html(ctx)}
  {classification_table(ctx)}</details>
</div></section>
{_company_section(ctx)}
<section class="band"><div class="wrap">
  <div class="sec">③ 데이터와 검증</div>
  <h2>모든 값은 출처와 기준일을 함께 기록합니다</h2>
  <h3>데이터 출처</h3>
  {sources_table(ctx)}
  <h3 style="margin-top:24px">검증 패널</h3>
  {checks_table(ctx)}
  <p class="small mut" style="margin-top:16px">한계: 정당 PBR 공식은 ROE와 성장률이 장기적으로 일정하다고 가정합니다. 재무 숫자의 공시 원문 대조(5개사)는 별도 대조표에 있습니다. 입력: <code>{e(ctx.screening_dir)}</code></p>
</div></section>
</main>
<script>window.addEventListener("load",()=>document.querySelectorAll(".js-plotly-plot").forEach(d=>Plotly.Plots.resize(d)));</script>
</body></html>
"""
