"""단일 HTML 리포트 생성. 예시 데이터와 실데이터 모두 같은 구성.

그래프는 Plotly로 그리고 plotly.js를 파일 안에 넣어(기본값) 인터넷 없이도 열리게 한다.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import Literal

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from screener.report.context import ReportContext
from screener.screening.classify import (
    VERDICT_CANDIDATE,
    VERDICT_EXCLUDED,
    VERDICT_LOSS,
    VERDICT_WATCH,
)
from screener.validation import summarize

G1, G2, ACC, MUT, LINE = "#1f6e4a", "#82b89b", "#e8590c", "#5d6a63", "#dfe5e1"
FONT = "Inter, 'Noto Sans KR', system-ui, sans-serif"
EOK = 100_000_000

SOURCE_TYPE_LABEL = {
    "market_aggregate": "시장 집계",
    "single_broker": "단일 증권사",
    "own_view": "내 전망",
}

e = html.escape


def pct(x: float | None, d: int = 1) -> str:
    """소수 → % 문자열. 값이 없으면 "—"."""
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x * 100:.{d}f}%"


def eok(x: float | None) -> str:
    """원 → 억 원 문자열. 값이 없으면 "—"."""
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x / EOK:,.0f}"


def _layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    opts = dict(margin=dict(l=56, r=16, t=16, b=48), showlegend=False)
    opts.update(kw)
    fig.update_layout(
        template="simple_white", height=height, font=dict(family=FONT, size=13, color="#141a17"),
        **opts,
    )
    return fig


def _div(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, default_width="100%",
                       config={"displaylogo": False, "responsive": True})


# --- 그래프 -----------------------------------------------------------------

def fig_scatter(ctx: ReportContext) -> go.Figure:
    """ROE–PBR 산점도 + 정당 PBR 곡선 + 회귀선 + 업종 중앙 PBR."""
    t = ctx.screening.table
    r, g = ctx.r, ctx.g
    fig = go.Figure()
    roe_grid = np.linspace(g + 0.0005, 0.21, 200)
    jp = (roe_grid - g) / (r - g)
    keep = jp <= 2.1
    fig.add_trace(go.Scatter(x=roe_grid[keep] * 100, y=jp[keep], mode="lines",
                             line=dict(color=G1, width=2.5), name="정당 PBR", hoverinfo="skip"))
    b0, b1 = ctx.regression
    xs = np.array([-0.03, 0.21])
    fig.add_trace(go.Scatter(x=xs * 100, y=b0 + b1 * xs, mode="lines",
                             line=dict(color=MUT, dash="dash", width=1), name="회귀선", hoverinfo="skip"))
    med = t["peer_median_pbr"].iloc[0]
    fig.add_hline(y=med, line=dict(color=G2, width=1),
                  annotation_text=f"업종 중앙 PBR {med:.2f}", annotation_position="top right")
    style = {
        "중앙값 이상": dict(color=LINE, size=9, line=dict(width=0)),
        VERDICT_LOSS: dict(color=MUT, size=10, symbol="x-thin", line=dict(color=MUT, width=2)),
        VERDICT_EXCLUDED: dict(color="white", size=10, line=dict(color=MUT, width=1.5)),
        VERDICT_WATCH: dict(color=G2, size=11, line=dict(width=0)),
        VERDICT_CANDIDATE: dict(color=ACC, size=13, line=dict(width=0)),
    }
    for verdict, st in style.items():
        sub = t[t["verdict"] == verdict]
        if sub.empty:
            continue
        labels = [
            (n + (" · 일회성" if f else "")) if (verdict == VERDICT_CANDIDATE or f) else ""
            for n, f in zip(sub["name"], sub["flags"])
        ]
        fig.add_trace(go.Scatter(
            x=sub["roe"] * 100, y=sub["pbr"], mode="markers+text", marker=st, name=verdict,
            text=labels,
            textposition=["middle left" if x > 0.17 else "middle right" for x in sub["roe"]],
            textfont=dict(color=ACC if verdict == VERDICT_CANDIDATE else MUT, size=12),
            customdata=np.c_[sub["name"], sub["verdict"]],
            hovertemplate="%{customdata[0]}<br>ROE %{x:.1f}%<br>PBR %{y:.2f}<br>%{customdata[1]}<extra></extra>",
        ))
    _layout(fig, 460, xaxis=dict(title="ROE (지배주주, 2025)", ticksuffix="%", range=[-3, 23]),
            yaxis=dict(title="PBR (배)", range=[0, 2.1]))
    return fig


def fig_multiples(ctx: ReportContext) -> go.Figure:
    """실제 배수와 정당 배수 막대."""
    c = ctx.company
    items = [("PBR 실제", c["pbr"], ACC, 2), ("PBR 정당", c["justified_pbr"], G1, 2),
             ("PER 정상 이익", c["per_normal"], ACC, 1), ("PER 정당", c["justified_per"], G1, 1),
             ("PER 보고 이익", c["per_reported"], LINE, 1)]
    fig = go.Figure(go.Bar(
        y=[i[0] for i in items][::-1], x=[i[1] for i in items][::-1], orientation="h",
        marker_color=[i[2] for i in items][::-1],
        text=[f"{i[1]:.{i[3]}f}배" for i in items][::-1], textposition="outside",
        hovertemplate="%{y}: %{x:.2f}배<extra></extra>",
    ))
    return _layout(fig, 280, margin=dict(l=110, r=40, t=10, b=30),
                   xaxis=dict(range=[0, max(i[1] for i in items) * 1.2], showticklabels=False))


def fig_waterfall(ctx: ReportContext) -> go.Figure:
    """보고 순이익 → 정상 순이익 워터폴(억 원)."""
    steps = ctx.normalization
    fig = go.Figure(go.Waterfall(
        x=[s[0] for s in steps], y=[s[1] / EOK for s in steps],
        measure=["absolute" if s[2] == "t" and i == 0 else "total" if s[2] == "t" else "relative"
                 for i, s in enumerate(steps)],
        text=[f"{s[1] / EOK:+,.0f}" if s[2] == "d" else f"{s[1] / EOK:,.0f}" for s in steps],
        textposition="outside",
        decreasing=dict(marker_color=ACC), increasing=dict(marker_color=G2),
        totals=dict(marker_color=G1), connector=dict(line=dict(color=LINE)),
    ))
    return _layout(fig, 300, yaxis=dict(range=[0, 950]))


def fig_heatmap(ctx: ReportContext) -> go.Figure:
    """시장이 가정한 장기 ROE (r × g)."""
    v = ctx.implied_grid.values
    z = v.to_numpy() * 100
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"g {c * 100:.0f}%" for c in v.columns], y=[f"r {i * 100:.0f}%" for i in v.index],
        text=[[f"{x:.1f}%" if np.isfinite(x) else "—" for x in row] for row in z],
        texttemplate="%{text}", colorscale=[[0, "#f2f6f3"], [1, G1]], reversescale=True,
        showscale=False, hovertemplate="%{y}, %{x}: %{text}<extra></extra>",
    ))
    ri, gi = list(v.index).index(ctx.r), list(v.columns).index(ctx.g)
    fig.add_shape(type="rect", x0=gi - 0.5, x1=gi + 0.5, y0=ri - 0.5, y1=ri + 0.5,
                  line=dict(color="#141a17", width=2))
    return _layout(fig, 280, margin=dict(l=56, r=8, t=8, b=32), yaxis=dict(autorange="reversed"))


# --- 표 ---------------------------------------------------------------------

def _table(headers: Sequence[str], rows: Sequence[Sequence[str]], numeric: Sequence[bool]) -> str:
    th = "".join(f'<th class="{"n" if n else ""}">{e(h)}</th>' for h, n in zip(headers, numeric))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"n" if n else ""}">{c}</td>' for c, n in zip(r, numeric)) + "</tr>"
        for r in rows
    )
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _tag(verdict: str) -> str:
    cls = {VERDICT_CANDIDATE: "t-c", VERDICT_WATCH: "t-w", VERDICT_LOSS: "t-l"}.get(verdict, "t-x")
    return f'<span class="tag {cls}">{e(verdict)}</span>'


def screening_table(ctx: ReportContext) -> str:
    t = ctx.screening.table
    order = {VERDICT_CANDIDATE: 0, VERDICT_WATCH: 1, VERDICT_EXCLUDED: 2, VERDICT_LOSS: 3}
    low = t[t["verdict"].isin(order) & t["below_median"]].copy()
    low["_o"] = low["verdict"].map(order)
    low["_f"] = low["flags"].astype(bool)
    low = low.sort_values(["_o", "_f", "ratio"])
    rows = [
        [e(r.name), pct(r.roe), f"{r.pbr:.2f}",
         f"{r.justified_pbr:.2f}" if r.justified_pbr > 0 else "—",  # 적자는 NaN → "—"
         f"{round(r.ratio * 100)}%" if np.isfinite(r.ratio) else "—", _tag(r.verdict), e(r.reason)]
        for r in low.itertuples()
    ]
    return _table(["기업", "ROE", "PBR", "정당 PBR", "실제/정당", "판정", "이유"], rows,
                  [False, True, True, True, True, False, False])


def peer_table(ctx: ReportContext) -> str:
    rows = []
    for grp in ctx.screening.peer_groups.values():
        fb = "; ".join(" → ".join(p) for p in grp.fallback_paths.values()) or "사용 안 함"
        excl = ", ".join(f"{k}({v})" for k, v in grp.excluded.items()) or "없음"
        q = grp.pbr_quantiles
        rq = grp.roe_quantiles
        rows.append([e(grp.key), str(grp.n),
                     f"{q['q25']:.2f} / {q['q50']:.2f} / {q['q75']:.2f}",
                     f"{pct(rq['q25'])} / {pct(rq['q50'])} / {pct(rq['q75'])}", e(excl), e(fb)])
    return _table(["비교집단", "표본 수", "PBR 25/50/75%", "ROE 25/50/75%", "제외 종목", "대체 규칙"],
                  rows, [False, True, True, True, False, False])


def consensus_block(ctx: ReportContext) -> str:
    c = ctx.company
    rows = [[e(r["source"]), e(SOURCE_TYPE_LABEL[r["source_type"]]),
             e(r["basis_date"]) + (" <span class=\"mut\">(입력일)</span>" if r["date_fallback"] else ""),
             eok(r["value"]), f"{r['forward_per']:.2f}배"] for r in ctx.consensus_rows]
    for t, avg in ctx.consensus_by_type.items():
        rows.append([f"<b>{e(avg.label.split(' (')[0])}</b>", e(SOURCE_TYPE_LABEL[t]), "",
                     f"<b>{eok(avg.value)}</b>",
                     f"<b>{c['market_cap'] / avg.value:.2f}배</b>"])
    m = ctx.consensus_mixed
    if m is not None and m.value:
        rows.append(["<b>선택 입력 평균 (혼합, 명시 선택)</b>",
                     e(" + ".join(SOURCE_TYPE_LABEL[t] for t in m.source_types)), "",
                     f"<b>{eok(m.value)}</b>", f"<b>{c['market_cap'] / m.value:.2f}배</b>"])
    note = (f'<p class="small mut">출처별 최신값 하나씩, 기준일 {e(m.as_of if m else "")}. '
            f"평균에 쓴 출처 수는 {m.n_sources if m else 0}개이며 추정 기관 수가 아닙니다. "
            "대상 회계연도·이익 정의가 다른 입력은 평균에 넣지 않습니다.</p>")
    if m is not None and m.date_fallback_sources:
        note += (f'<p class="small mut">기준일 열의 "(입력일)"은 전망 기준일을 몰라 입력일로 대체한 값입니다: '
                 f'{e(", ".join(m.date_fallback_sources))}.</p>')
    return _table(["출처", "구분", "기준일", "순이익(억)", "선행 PER"], rows,
                  [False, False, False, True, True]) + note


def five_year_table(ctx: ReportContext) -> str:
    rows = [[str(r.year), eok(r.revenue), eok(r.operating_income),
             eok(r.net_income) + (" *" if r.net_income != r.net_income_normal else ""),
             eok(r.net_income_normal), pct(r.normal_roe)] for r in ctx.five_year.itertuples()]
    return _table(["연도", "매출", "영업이익", "지배주주 순이익", "정상 순이익", "정상 ROE"], rows,
                  [False, True, True, True, True, True])


def dupont_table(ctx: ReportContext) -> str:
    """보고 기준과 정상 기준 ROE 분해를 한 표에 보인다."""
    d, dn = ctx.dupont_years, ctx.dupont_years_normal
    ch, chn = ctx.dupont_change, ctx.dupont_change_normal
    y0, y1 = sorted(d)

    def contrib(k: str, both: bool) -> str:
        a = f"{ch.contributions[k] * 100:+.2f}%p"
        return f"{a} / {chn.contributions[k] * 100:+.2f}%p" if both else a

    rows = [
        ["순이익률 (보고)", pct(d[y0].margin), pct(d[y1].margin), f"{ch.contributions['margin'] * 100:+.2f}%p"],
        ["순이익률 (정상)", pct(dn[y0].margin), pct(dn[y1].margin), f"{chn.contributions['margin'] * 100:+.2f}%p"],
        ["자산회전율", f"{d[y0].turnover:.3f}회", f"{d[y1].turnover:.3f}회", contrib("turnover", True)],
        ["재무레버리지", f"{d[y0].leverage:.2f}배", f"{d[y1].leverage:.2f}배", contrib("leverage", True)],
        ["<b>ROE (보고)</b>", f"<b>{pct(d[y0].roe)}</b>", f"<b>{pct(d[y1].roe)}</b>",
         f"<b>{ch.delta_roe * 100:+.2f}%p</b>"],
        ["<b>ROE (정상)</b>", f"<b>{pct(dn[y0].roe)}</b>", f"<b>{pct(dn[y1].roe)}</b>",
         f"<b>{chn.delta_roe * 100:+.2f}%p</b>"],
    ]
    warn = sorted({w for r in [*d.values(), *dn.values()] for w in r.warnings})
    note = ('<p class="small mut">보고 기준은 지배주주 순이익, 정상 기준은 일회성 손익을 걷어낸 순이익입니다. '
            "자산회전율·재무레버리지는 두 기준이 같고, 기여도는 '보고 / 정상' 순서입니다. "
            "기여도는 세 요소를 바꾸는 순서 6가지의 평균(Shapley)이며 합이 ROE 변화와 같습니다. "
            "ROE는 평균 자본 기준이라 기말 자본 기준인 5년 실적 표의 정상 ROE와 조금 다릅니다.</p>")
    if warn:
        note += "".join(f'<p class="small warn">⚠ {e(w)}</p>' for w in warn)
    return _table(["요소", str(y0), str(y1), "ROE 변화 기여"], rows, [False, True, True, True]) + note


def sources_table(ctx: ReportContext) -> str:
    """데이터 출처와 연결 상태."""
    rows = [[e(r["item"]), e(r["source"]), e(r["basis"]), e(r["check"]),
             f'<span class="tag t-x">{e(r["status"])}</span>'] for r in ctx.data_sources]
    return _table(["항목", "출처", "기준", "검증", "상태"], rows, [False] * 5)


def thesis_block(ctx: ReportContext) -> str:
    if ctx.thesis is None:
        return (f'<p class="mut">투자 논제가 아직 없습니다. <code>{e(ctx.thesis_path)}</code>에 '
                "claim, supporting, opposing, change_conditions, next_review 항목으로 작성하면 여기에 표시됩니다.</p>")
    t = ctx.thesis

    def lst(v) -> str:
        items = v if isinstance(v, list) else ([v] if v else [])
        return "<ul>" + "".join(f"<li>{e(str(i))}</li>" for i in items) + "</ul>" if items else "—"

    return (f"<p><b>주장</b> {e(str(t.get('claim') or '—'))}</p>"
            f'<div class="grid3"><div><h4>지지 근거</h4>{lst(t.get("supporting"))}</div>'
            f'<div><h4>반대 근거</h4>{lst(t.get("opposing"))}</div>'
            f'<div><h4>판단을 바꿀 조건</h4>{lst(t.get("change_conditions"))}</div></div>'
            f"<p class=\"small mut\">다음 확인일 {e(str(t.get('next_review') or '—'))}</p>")


def checks_table(ctx: ReportContext) -> str:
    cls = {"통과": "t-w", "경고": "t-x", "실패": "t-f"}
    rows = [[e(c.category), e(c.name), f'<span class="tag {cls[c.status]}">{c.status}</span>', e(c.reason)]
            for c in sorted(ctx.checks, key=lambda c: {"실패": 0, "경고": 1, "통과": 2}[c.status])]
    s = summarize(ctx.checks)
    head = f'<p class="mut">통과 {s["통과"]} · 경고 {s["경고"]} · 실패 {s["실패"]}. 실패 항목도 숨기지 않습니다.</p>'
    return head + _table(["분류", "점검", "결과", "이유"], rows, [False, False, False, False])


# --- 페이지 -----------------------------------------------------------------

CSS = """
:root{--bg:#fff;--ink:#141a17;--mut:#5d6a63;--line:#dfe5e1;--soft:#f2f6f3;--g1:#1f6e4a;--g2:#82b89b;--acc:#e8590c;--neg:#b3261e}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,"Noto Sans KR",system-ui,sans-serif}
.band{padding:clamp(24px,3.5vw,48px) max(5vw,16px)}.wrap{max-width:1180px;margin:0 auto}
h1{font-size:clamp(28px,4vw,42px);line-height:1.1;margin:0 0 10px}
h2{font-size:clamp(21px,2.5vw,28px);line-height:1.2;margin:0 0 6px}
h3{font-size:17px;margin:0 0 10px}h4{font-size:14px;margin:0 0 4px;color:var(--mut)}
.mut{color:var(--mut)}.small{font-size:13px}.warn{color:var(--neg)}
header.band{border-bottom:1px solid var(--line)}
.meta{display:flex;flex-wrap:wrap;gap:6px 22px;font-size:14px;color:var(--mut)}.meta b{color:var(--ink);font-weight:500}
.note{display:inline-block;margin-top:12px;font-size:13px;padding:4px 10px;background:#fff4e6;border:1px solid #ffd8a8;border-radius:6px}
.assume{background:var(--soft);border-bottom:1px solid var(--line);padding:12px max(5vw,16px);font-size:14px}
.assume .wrap{display:flex;flex-wrap:wrap;gap:8px 28px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:10px;overflow:hidden;margin:18px 0}
.kpi{background:var(--bg);padding:14px 16px}.kpi span{display:block;font-size:13px;color:var(--mut)}
.kpi b{font:600 26px Inter;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-weight:500;color:var(--mut);font-size:13px}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.tag{display:inline-block;font-size:12px;padding:2px 8px;border-radius:999px;white-space:nowrap}
.t-c{background:var(--acc);color:#fff}.t-x{background:var(--soft);color:var(--mut);border:1px solid var(--line)}
.t-w{background:var(--g2);color:#fff}.t-f{background:var(--neg);color:#fff}
.t-l{background:var(--bg);color:var(--mut);border:1px dashed var(--mut)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:24px;margin-top:20px}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:16px}
.card{border:1px solid var(--line);border-radius:12px;padding:18px}
.callout{margin-top:12px;padding:12px 14px;border-left:3px solid var(--acc);background:var(--soft);font-size:15px}
.sec{font:600 14px Inter;color:var(--g1);margin-bottom:4px}
section+section{border-top:1px solid var(--line)}.scroll{overflow-x:auto}
ul{margin:4px 0;padding-left:20px}
"""


def render_html(ctx: ReportContext, plotly_js: Literal["inline", "cdn"] = "inline") -> str:
    """리포트 HTML 문자열을 만든다."""
    c = ctx.company
    t = ctx.screening.table
    counts = ctx.screening.counts()
    low_n = int(t["below_median"].sum())
    grp = next(iter(ctx.screening.peer_groups.values()))
    kpis = [("업종 중앙 PBR", f"{grp.pbr_quantiles['q50']:.2f}배"),
            ("업종 중앙 ROE", pct(grp.roe_quantiles["q50"])), ("저PBR 기업", f"{low_n}개"),
            ("후보", f"{counts.get(VERDICT_CANDIDATE, 0)}개"), ("제외", f"{counts.get(VERDICT_EXCLUDED, 0)}개"),
            ("판정 불가(적자)", f"{counts.get(VERDICT_LOSS, 0)}개")]
    kpi_html = "".join(f"<div class=\"kpi\"><span>{a}</span><b>{b}</b></div>" for a, b in kpis)
    cfg = ctx.screening.config
    js = (f"<script>{get_plotlyjs()}</script>" if plotly_js == "inline"
          else '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>')
    sample_note = f'<span class="note">{e(ctx.note)}</span>' if ctx.is_sample else ""

    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(ctx.title)}</title><style>{CSS}</style>{js}</head>
<body>
<header class="band"><div class="wrap">
  <h1>{e(ctx.title)}</h1>
  <div class="meta"><span>기준일 <b>{e(ctx.as_of)}</b></span><span>모집단 <b>{len(t)}개사</b></span>
  <span>재무 <b>2025 사업보고서, 지배주주 기준</b></span><span>생성 <b>python -m screener.report</b></span></div>
  {sample_note}
</div></header>
<div class="assume"><div class="wrap">
  <span><b>가정</b></span><span>자기자본비용 r <b>{pct(ctx.r)}</b></span><span>장기성장률 g <b>{pct(ctx.g)}</b></span>
  <span>후보 기준 실제/정당 &lt; {cfg.candidate_ratio:.0%}, 제외 ≥ {cfg.justified_ratio:.0%}</span>
  <span>최소 비교 표본 {cfg.min_peers}개사</span>
</div></div>
<main>
<section class="band"><div class="wrap">
  <div class="sec">① 업종 스크리닝</div>
  <h2>{e(ctx.headline_screen)}</h2>
  <p class="mut" style="margin:0">업종 중앙값보다 PBR이 낮은 기업을 고른 뒤, 맥킨지의 가치 결정 공식에서 나온 정당 PBR = (ROE − g) / (r − g)과 비교해 할인이 정당한지 판정했습니다.</p>
  <div class="kpis">{kpi_html}</div>
  {_div(fig_scatter(ctx))}
  <p class="small mut">주황: 후보(정당 PBR 대비 {cfg.candidate_ratio:.0%} 미만) · 연초록: 관찰 · 빈 원: 제외 · ×: 판정 불가(적자) · 회색: 업종 중앙값 이상 · 초록 실선: 정당 PBR 곡선 · 점선: 회귀선</p>
  <h3 style="margin-top:24px">저PBR 기업 판정</h3>
  {screening_table(ctx)}
  <h3 style="margin-top:24px">비교집단 근거</h3>
  {peer_table(ctx)}
</div></section>
<section class="band"><div class="wrap">
  <div class="sec">② 기업 리포트 <span class="mut small">{e(c['name'])} · 시가총액 {eok(c['market_cap'])}억 원 · 주가 {c['price']:,}원</span></div>
  <h2>{e(ctx.headline_company)}</h2>
  <div class="grid2">
    <div class="card"><h3>실제 배수와 정당 배수</h3>{_div(fig_multiples(ctx))}
      <div class="callout">현재 주가는 이 회사의 ROE가 장기적으로 {pct(c['implied_roe'])}로 내려간다고 가정한다. 최근 정상 ROE는 {pct(c['normal_roe'])}다. 이 차이를 설명하는 근거(업황, 경쟁, 증설 부담)를 찾는 것이 다음 분석이다.</div></div>
    <div class="card"><h3>이익 정상화: 보고 순이익 → 정상 순이익 (억 원)</h3>{_div(fig_waterfall(ctx))}
      <p class="small mut">보고 ROE {pct(c['reported_roe'])}는 유형자산 처분이익 때문입니다. 판정에는 정상 ROE {pct(c['normal_roe'])}를 씁니다.</p></div>
    <div class="card"><h3>시장이 가정한 장기 ROE (r × g)</h3>{_div(fig_heatmap(ctx))}
      <p class="small mut">현재 PBR {c['pbr']:.2f}배가 정당하려면 필요한 장기 ROE입니다. 테두리 칸이 현재 가정입니다.</p></div>
    <div class="card"><h3>컨센서스 입력 → 선행 PER (2027E)</h3>{consensus_block(ctx)}</div>
  </div>
  <div class="grid2">
    <div><h3>5년 실적 (억 원)</h3>{five_year_table(ctx)}<p class="small mut">* 일회성 손익 포함</p></div>
    <div><h3>ROE 분해 (듀퐁)</h3>{dupont_table(ctx)}</div>
  </div>
  <div class="card" style="margin-top:24px"><h3>투자 논제</h3>{thesis_block(ctx)}</div>
</div></section>
<section class="band"><div class="wrap">
  <div class="sec">③ 데이터와 검증</div>
  <h2>모든 값은 출처와 기준일을 함께 기록합니다</h2>
  <h3>데이터 출처</h3>
  {sources_table(ctx)}
  <h3 style="margin-top:24px">검증 패널</h3>
  {checks_table(ctx)}
  <p class="small mut" style="margin-top:16px">한계: 정당 PBR 공식은 ROE와 성장률이 장기적으로 일정하다고 가정합니다. ROIC 기준 공식과 정식 DCF는 최종 후보에만 적용할 예정입니다.</p>
</div></section>
</main>
<script>window.addEventListener("load",()=>document.querySelectorAll(".js-plotly-plot").forEach(d=>Plotly.Plots.resize(d)));</script>
</body></html>
"""
