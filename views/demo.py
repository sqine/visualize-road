"""시연 — 보고서 형식. 성북구 4개 동의 현행 실태 → 최적 배치 → 전략별 비교 → 민감도 분석.

계산은 하지 않는다. 배치는 data/sensitivity_grid.parquet(예산 × δ 전수 탐색 사전계산)의
선정 구간을 그대로 꺼내 그리므로 시나리오를 바꾸면 바로 반영된다.
용어는 발표자료(PPT)를 따른다: 경사위험 방지, 하류 전이위험, 위험경계, 경계쌍, 전이위험 가중치 δ.
"""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import base64  # noqa: E402
import colorsys  # noqa: E402
import math  # noqa: E402

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pydeck as pdk  # noqa: E402
import streamlit as st  # noqa: E402

from utils import basemap  # noqa: E402
from utils import region as R  # noqa: E402
from utils import sensitivity_viz as V  # noqa: E402

C_BG = [175, 184, 197, 120]
C_HEAT = [31, 111, 235, 235]
C_SEL = [224, 103, 74, 245]
C_BND = [33, 41, 66]        # 경계쌍 — 위험(빨강 계열)·열선(파랑)과 겹치지 않는 진한 남색
C_DONG = [80, 90, 110, 170]
INK = "#2B3348"
PLAN_COLORS = {"현행 실제": "#5B8DEF", "경사 기준": "#C9CFD8", "통행량 기준": "#AEB6C2",
               "위험×통행량": "#7D8796", "제안": "#E0674A"}

CSS = """
<style>
.block-container {max-width: 1080px; padding-top: 4rem;}
.rp-kicker {color:#C23B22; font-size:0.85rem; font-weight:600; letter-spacing:0.02em; margin-bottom:0.2rem;}
.rp-title {font-size:1.85rem; font-weight:700; line-height:1.35; color:#2B3348; margin:0.1rem 0 0.35rem 0;}
.rp-sub {color:#5B6576; font-size:1.0rem; margin-bottom:0.2rem;}
.block-container h2 {font-size:1.45rem;}
.rp-abs {background:#F6F7F9; border-left:3px solid #E0674A; padding:0.9rem 1.1rem; border-radius:4px;
         color:#2B3348; line-height:1.75; margin:0.6rem 0 1.2rem 0;}
.rp-fig {color:#5B6576; font-size:0.86rem; line-height:1.6; margin:0.2rem 0 1.6rem 0;}
.rp-fig b {color:#2B3348;}
.rp-src {color:#8A93A3; font-size:0.8rem; line-height:1.6; border-top:1px solid #E6E9EE; padding-top:0.8rem; margin-top:2rem;}
</style>
"""


# ══════════════════════════════════════════════════════════════════════
# 데이터 (발표 대상지 · 앱 기본 설정)
# ══════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="시연 데이터를 준비하는 중...")
def _load():
    files = R.find_seoul_files([R.PROJECT_ROOT])
    L, E, geom = R.load_seoul(files)
    flows = [str(f["path"]) for f in R.scan_flow_files([R.PROJECT_ROOT])]
    flow = R.load_flow(flows)[0] if flows else None
    polys = R.load_dong_polygons()
    dong = R.assign_dong(L, polys, flow)
    G = R.build_region_graph(R.Region(R.PRESET_GU, R.PRESET_DONGS, True), L, E, dong, flow)
    ctx = R.prepare(G, R.OptConfig())
    gdf, meta = R.load_grid()
    return G, geom, polys, ctx, gdf, meta


def _row(name, r) -> dict:
    return {"선정 기준": name, "선정": r["n"],
            "평균경사": r["mean_slope"], "평균통행": r["mean_flow"],
            "경사위험 방지": r["benefit"], "위험경계": r["boundary"],
            "하류 전이위험": r["exposure"]}


@st.cache_data(show_spinner=False)
def _greedy_rows(B: float) -> list[dict]:
    """경사 기준 · 통행량 기준 — 값이 큰 순으로 예산이 찰 때까지 담는다 (발표 결과·01)."""
    G, _, _, ctx, _, _ = _load()
    ln = {n: (G.nodes[n].get("length_m") or 0.0) for n in ctx.cand}
    out = []
    for name, key in (("경사 기준", lambda n: ctx.slope[n]), ("통행량 기준", lambda n: ctx.flow[n])):
        S, spent = set(), 0.0
        for n in sorted(ctx.cand, key=key, reverse=True):
            c = ln[n] * ctx.cfg.cost_per_m
            if spent + c <= B:
                S.add(n)
                spent += c
        out.append(_row(name, R.plan_metrics(ctx, S, B)))
    return out


def _grid_row(name, g: pd.Series, ctx) -> dict:
    S = R.grid_selection(ctx, g)
    return {"선정 기준": name, "선정": int(g["선정"]),
            "평균경사": float(np.mean([ctx.slope[n] for n in S])) if S else None,
            "평균통행": float(np.mean([ctx.flow[n] for n in S])) if S else None,
            "경사위험 방지": float(g["경사위험방지"]), "위험경계": int(g["위험경계"]),
            "하류 전이위험": float(g["전이위험_하류통행"])}


# ══════════════════════════════════════════════════════════════════════
# 지도
# ══════════════════════════════════════════════════════════════════════
def _ramp(v: float) -> list[int]:
    """미끄러질 확률 0~1 → 같은 색상(적갈)의 명도만 바꾼다. 밝을수록 안전, 어두울수록 위험."""
    if v is None or not np.isfinite(v):          # 경사 자료가 없는 구간
        return [200, 205, 212, 200]
    v = float(np.clip(v, 0, 1))
    light = 0.86 - 0.58 * v                     # 명도 86% → 28%
    r, g, b = colorsys.hls_to_rgb(8 / 360, light, 0.72)
    return [int(r * 255), int(g * 255), int(b * 255), 235]


def _dashed(path: list, on_m: float = 55.0, off_m: float = 35.0) -> list[list]:
    """선을 on_m 길이 조각으로 잘라 점선처럼 그린다 (지도 단위, 시연 확대 수준 기준)."""
    if len(path) < 2:
        return [path]
    ky = 111_320.0
    kx = ky * math.cos(math.radians(path[0][1]))
    out, cur, pos, draw = [], [path[0]], 0.0, True
    period = on_m if draw else off_m
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        seg = math.hypot((x1 - x0) * kx, (y1 - y0) * ky)
        t = 0.0
        while seg - t > 1e-9:
            step = min(period - pos, seg - t)
            t += step
            pos += step
            pt = [x0 + (x1 - x0) * t / seg, y0 + (y1 - y0) * t / seg]
            if draw:
                cur.append(pt)
            if pos >= period - 1e-9:
                if draw and len(cur) > 1:
                    out.append(cur)
                draw = not draw
                pos = 0.0
                period = on_m if draw else off_m
                cur = [pt]
    if draw and len(cur) > 1:
        out.append(cur)
    return out or [path]


def _dash_rows(rows: list[dict]) -> list[dict]:
    return [dict(r, path=p) for r in rows for p in _dashed(r["path"])]


def _paths(G, geom, nodes, color, width, tag="") -> list[dict]:
    out = []
    for n in nodes:
        a = G.nodes[n]
        lid = str(a.get("link_id") or n)
        if geom is not None and lid in geom.index:
            g = geom.loc[lid]
            path = [[float(x), float(y)] for x, y in zip(g["xs"], g["ys"])]
        else:
            path = [[a["lon"], a["lat"]], [a["lon"] + 1e-5, a["lat"] + 1e-5]]
        s = a.get("slope_pct")
        out.append({"path": path, "color": color(n) if callable(color) else color,
                    "width": width(n) if callable(width) else width,
                    "title": tag or f"구간 {lid}",
                    "body": f"{a.get('dong') or '-'} · 경사 {'-' if s is None else f'{s:.1f}'}% · "
                            f"유동인구 {a.get('flow_sum') or 0:.1f}"})
    return out


def _path_layer(data, lid) -> pdk.Layer:
    return pdk.Layer("PathLayer", data=data, id=lid, get_path="path", get_color="color",
                     get_width="width", width_units='"pixels"', width_min_pixels=1,
                     cap_rounded=True, joint_rounded=True, pickable=True)


# 경계쌍 표시 — GPS 방향 표시처럼 원 안의 삼각형이 상류 → 하류(녹은 물이 흐르는 쪽)를 가리킨다
_ARROW_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64' viewBox='0 0 64 64'>"
    "<circle cx='32' cy='32' r='27' fill='rgb(33,41,66)' stroke='white' stroke-width='5'/>"
    "<path d='M32 13 L45 43 L32 36 L19 43 Z' fill='white'/></svg>")
_ARROW_ICON = {"url": "data:image/svg+xml;base64," + base64.b64encode(_ARROW_SVG.encode()).decode(),
               "width": 64, "height": 64, "anchorY": 32}


def _boundary_layers(G, pairs, lid) -> list[pdk.Layer]:
    """경계쌍(위험경계)의 하류 지점. 삼각형은 상류 구간에서 하류 구간으로 향하는 방향."""
    if not pairs:
        return []
    rows = []
    for i, j in pairs:
        a, b = G.nodes[i], G.nodes[j]
        dx = (b["lon"] - a["lon"]) * math.cos(math.radians(b["lat"]))
        dy = b["lat"] - a["lat"]
        bearing = math.degrees(math.atan2(dx, dy))          # 북쪽 기준 시계 방향
        s = b.get("slope_pct")
        rows.append({"p": [b["lon"], b["lat"]], "angle": -bearing, "icon": _ARROW_ICON,
                     "title": "경계쌍 하류 (재결빙 위험)",
                     "body": f"{b.get('dong') or '-'} · 하류 경사 {'-' if s is None else f'{s:.1f}'}% · "
                             f"낙차 {(a.get('z') or 0) - (b.get('z') or 0):.1f} m"})
    return [pdk.Layer("IconLayer", rows, id=f"{lid}-p", get_position="p", get_icon="icon",
                      get_angle="angle", get_size=20, size_units='"pixels"', pickable=True)]


def _deck(G, polys, layers, height=430, zoom=13.7) -> pdk.Deck:
    lat = float(np.mean([G.nodes[n]["lat"] for n in G.nodes()]))
    lon = float(np.mean([G.nodes[n]["lon"] for n in G.nodes()]))
    dl = [{"polygon": r.tolist()} for (g, d), rings in polys.items()
          if g == R.PRESET_GU and d in R.PRESET_DONGS for r in rings]
    layers = [pdk.Layer("PolygonLayer", dl, id="dong", get_polygon="polygon", filled=False,
                        stroked=True, get_line_color=C_DONG, line_width_min_pixels=1.5)] + layers
    tip = {"html": "<b>{title}</b><br/>{body}", "style": {"fontSize": "12px"}}
    view = pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom)
    if basemap.is_offline(st.session_state):
        return pdk.Deck(layers=basemap.offline_layers() + layers, initial_view_state=view,
                        map_provider=None, map_style=None, tooltip=tip, height=height)
    return pdk.Deck(layers=layers, initial_view_state=view, map_provider="carto",
                    map_style=pdk.map_styles.CARTO_LIGHT, tooltip=tip, height=height)


def _bounds(ctx, S) -> list[tuple]:
    return [(i, j) for (i, j) in ctx.D_all if i in S and j not in S]


def _metric(col, label, value, note=None, good=None):
    """보고서용 수치. note 는 설명 문구(화살표 없음), good 은 증감 표시(줄면 초록)."""
    if good is not None:
        col.metric(label, value, good, delta_color="inverse")
        return
    try:
        col.metric(label, value, note, delta_color="off", delta_arrow="off")
    except TypeError:
        col.metric(label, value, note, delta_color="off")


def _fig(n, text):
    st.markdown(f"<div class='rp-fig'><b>그림 {n}.</b> {text}</div>", unsafe_allow_html=True)


def _tbl(n, text):
    st.markdown(f"<div class='rp-fig'><b>표 {n}.</b> {text}</div>", unsafe_allow_html=True)


def _footer():
    st.markdown(
        "<div class='rp-src'>자료: 서울특별시 자치구별 도로열선 설치 현황(서울 열린데이터광장) · 서울특별시 10 m 도로구간 추정 "
        "유동인구(B030, 2016.12, 평일 06~11시) · 국토지리정보원 수치지형도 1:1,000 · Dadkhah et al.(2026) WinterLab 빙판 보행 "
        "58세션 · 행정동 경계(2023.7). 결과는 골목길 후보군 안에서의 전략 비교로 해석합니다.</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# 보고서
# ══════════════════════════════════════════════════════════════════════
st.markdown(CSS, unsafe_allow_html=True)
G, geom, polys, ctx, gdf, meta = _load()
cur = ctx.current
golmok = [n for n in G.nodes() if G.nodes[n].get("road_type") == "골목길"]
heat = [n for n in G.nodes() if G.nodes[n].get("heating_installed_precise")]
cur_links = set(R.M.installed_links(G, golmok_only=True))
rt = R.risk_table(G)
gm = rt[rt.road_type == "골목길"]
steep = gm[gm.steep]

st.markdown("<div class='rp-kicker'>시연 · 서울 성북구 4개 동</div>", unsafe_allow_html=True)
st.markdown("<div class='rp-title'>열선 융설수의 하류 위험전이 효과를 고려한 골목길 도로열선 최적 배치</div>",
            unsafe_allow_html=True)
st.markdown("<div class='rp-sub'>보행자 중심 MILP 모형 — 경사위험과 하류 전이위험을 함께 고려한 배치 전략</div>",
            unsafe_allow_html=True)
st.markdown(
    "<div class='rp-abs'>열선이 녹인 물은 경사를 따라 흘러 열선이 없는 하류 구간에서 다시 얼어붙습니다. "
    "이 시연은 정릉2동·정릉3동·성북동·돈암2동의 후보 골목길 847구간을 대상으로, 보행자가 미끄러질 "
    "<b>기대 건수(경사위험)</b>를 최대한 막으면서 상류에만 열선이 깔려 하류로 위험이 넘어가는 "
    "<b>위험경계</b>를 줄이는 배치를 보여 줍니다. 모든 결과는 미리 계산해 둔 예산 × 전이위험 가중치 δ "
    "전수 탐색에서 꺼내 그립니다.</div>", unsafe_allow_html=True)

PHASES = ["① 현행 진단", "② 최적 배치"]
try:
    phase = st.segmented_control("단계", PHASES, default=PHASES[0], required=True, key="demo_phase",
                                 label_visibility="collapsed")
except TypeError:   # 구버전 Streamlit
    phase = st.radio("단계", PHASES, horizontal=True, key="demo_phase", label_visibility="collapsed")

if phase == PHASES[0]:
    k = st.columns(4)
    _metric(k[0], "위험군 골목길", f"{steep.length_m.sum()/1000:,.1f} km",
            f"경사 5.56% 이상 · 골목길의 {100*steep.length_m.sum()/max(gm.length_m.sum(),1):.0f}%")
    _metric(k[1], "위험군 골목길 커버리지", f"{100*steep[steep.heat].length_m.sum()/max(steep.length_m.sum(),1):.1f}%",
            "현행 열선 기준")
    _metric(k[2], "현행 경계쌍", f"{cur['boundary']}곳", "열선 위 · 미설치 아래")
    _metric(k[3], "현행 경사위험 방지", f"{cur['benefit']:,.1f}건", f"현행 열선 {len(cur_links)}구간")

    # ── 1. 현행 열선 실태 ─────────────────────────────────────────────────
    st.header("1. 현행 열선 실태")
    st.markdown(
        "상류에만 열선을 깔고 하류를 비워 두면 하류 위험전이가 생깁니다. 서울 전역에는 이런 경계쌍이 1,308곳 있고, "
        "그 하류 골목길은 일반 골목길보다 1.8배 가파르고 1.54배 미끄럽습니다. 대상지 4개 동에는 낙차 2 m 이상이면서 "
        f"열선이 위, 미설치 구간이 아래인 경계쌍이 **{cur['boundary']}곳** 있으며, 모두 경사가 급하고 사람이 많이 다니는 길목입니다.")
    risk_of = dict(zip(rt.link_id, rt.risk))
    _rk = lambda n: risk_of.get(str(G.nodes[n].get("link_id") or n))  # noqa: E731
    layers = [
        _path_layer(_paths(G, geom, golmok, lambda n: _ramp(_rk(n)), 2.5), "risk"),
        _path_layer(_dash_rows(_paths(G, geom, heat, C_HEAT, 5, "현행 열선")), "heat"),
        *_boundary_layers(G, _bounds(ctx, cur_links), "cur"),
    ]
    st.pydeck_chart(_deck(G, polys, layers, 480), use_container_width=True)
    _fig(1, "현행 열선과 경계쌍. 골목길은 미끄러질 확률 P(MAA &lt; 경사)를 명도로 나타내며 어두울수록 위험합니다. "
            "파란 점선은 현행 열선, 남색 원은 경계쌍의 하류 지점이며 원 안의 삼각형은 녹은 물이 흘러가는 방향(열선 구간 → 미설치 구간)입니다. 열선 끝에서 흘러 내려간 물이 다시 얼 수 있는 곳입니다.")
    _footer()
    st.stop()

if gdf is None:
    st.warning("미리 계산한 전수 탐색 결과(data/sensitivity_grid.parquet)가 없어 2~4절을 표시할 수 없습니다.")
    st.stop()

# ── 2. 최적 배치 ─────────────────────────────────────────────────────
st.header("2. 최적 배치")
budgets = sorted(gdf["_B"].unique())
curB = min(budgets, key=lambda b: abs(b - cur["spent_won"]))
s2B = min(budgets, key=lambda b: abs(b - 1.3 * cur["spent_won"]))
summ = R.grid_summary(gdf, "감소%_하류통행").set_index("_B")
SCEN = {"S1 · 재배치 (예산 동결, δ = 4)": (curB, 4.0),
        "S2 · 효율 최대 (예산 +30%, δ = 5)": (s2B, 5.0),
        "직접 조정": None}
sc = st.radio("시나리오", list(SCEN), horizontal=True, key="demo_sc")
if SCEN[sc] is None:
    c = st.columns([2, 1.3])
    B = c[0].select_slider("예산", options=budgets, value=curB, key="demo_B",
                           format_func=lambda b: f"{b/1e8:,.2f}억" + (" (현행)" if b == curB else ""))
    knee = summ.at[B, "하한δ"]
    dopts = [d for d in sorted(gdf.loc[gdf["_B"] == B, "δ"]) if d > 0]
    dv = c[1].select_slider("전이위험 가중치 δ", options=dopts, value=knee if knee in dopts else dopts[0],
                            key="demo_d", format_func=lambda v: f"{v:g}" + (" (전환점)" if v == knee else ""))
else:
    B, dv = SCEN[sc]
line = gdf[gdf["_B"] == B].sort_values("δ")
r0 = line[line["δ"] == 0].iloc[0]
r1 = line[line["δ"] == dv].iloc[0]
S0, S1 = R.grid_selection(ctx, r0), R.grid_selection(ctx, r1)

st.markdown(
    f"예산 **{B/1e8:,.2f}억**에서 위험×통행량만 최대화한 배치(δ = 0)와 하류 전이위험까지 고려한 제안 모형(δ = {dv:g})을 "
    f"나란히 놓았습니다. 제안 모형은 현행보다 **{r1['경사위험방지']/max(cur['benefit'],1e-9):.1f}배** 많은 미끄러짐을 막고, "
    f"위험×통행량 배치와 비교하면 경사위험 방지를 **{r1['편익손실%']:.1f}%** 양보하는 대신 위험경계를 "
    f"**{int(r0['위험경계'])}곳에서 {int(r1['위험경계'])}곳**으로 줄입니다.")
m = st.columns(2)
for col, (lab, S, r, key) in zip(m, [("위험×통행량 (δ = 0)", S0, r0, "a"), (f"제안 δ = {dv:g}", S1, r1, "b")]):
    with col:
        st.markdown(f"**{lab}**")
        q = st.columns(3)
        _metric(q[0], "경사위험 방지", f"{r['경사위험방지']:,.1f}",
                f"현행 대비 {r['경사위험방지']/max(cur['benefit'],1e-9):.1f}배")
        if key == "a":
            _metric(q[1], "위험경계", f"{int(r['위험경계'])}곳", "δ = 0 기준")
        else:
            _metric(q[1], "위험경계", f"{int(r['위험경계'])}곳", good=f"{int(r['위험경계'] - r0['위험경계']):+d}곳")
        _metric(q[2], "선정 구간", f"{int(r['선정'])}곳", f"{r['연장m']/1000:,.2f} km")
        ly = [_path_layer(_paths(G, geom, golmok, C_BG, 1.5), f"bg{key}"),
              _path_layer(_paths(G, geom, S, C_SEL, 6, "선정 구간"), f"sel{key}"),
              *_boundary_layers(G, _bounds(ctx, S), f"b{key}")]
        st.pydeck_chart(_deck(G, polys, ly, 420, 13.8), use_container_width=True)
_fig(2, "같은 예산에서의 두 배치. 주황 선은 열선 선정 구간, 남색 원은 남는 위험경계(상류 설치 · 하류 미설치, "
        "낙차 2 m 이상)의 하류 지점이며 삼각형은 흐름 방향입니다. δ를 주면 선정 구간이 경사를 따라 이어지도록 바뀌어 하류로 넘어가는 경계가 줄어듭니다.")

# ── 3. 전략별 비교 ───────────────────────────────────────────────────
st.header("3. 전략별 비교")
st.markdown(
    "같은 예산이라도 무엇을 기준으로 고르느냐에 따라 결과가 갈립니다. 가파른 경사부터 고르면 통행량을 반영하지 못하고, "
    "통행량부터 고르면 경사가 낮은 구간을 택합니다. 위험과 통행량을 곱한 배치는 경사위험 방지가 가장 크지만 위험경계가 많고, "
    "제안 모형은 편익을 조금 양보해 위험경계를 크게 줄입니다.")
rows = [_row("현행 실제", cur), *_greedy_rows(float(B)),
        _grid_row("위험×통행량", r0, ctx), _grid_row(f"제안 δ = {dv:g}", r1, ctx)]
tb = pd.DataFrame(rows)
fmt1 = lambda v: "-" if v is None or pd.isna(v) else f"{v:,.1f}"  # noqa: E731
show = tb.assign(**{
    "평균경사": tb["평균경사"].map(lambda v: "-" if v is None or pd.isna(v) else f"{v:.2f}%"),
    "평균통행": tb["평균통행"].map(fmt1),
    "경사위험 방지": tb["경사위험 방지"].map(fmt1),
    "위험경계": tb["위험경계"].map(lambda v: f"{int(v)}곳"),
    "하류 전이위험": tb["하류 전이위험"].map(fmt1),
})
st.dataframe(show, hide_index=True, use_container_width=True)
_tbl(1, f"예산 {B/1e8:,.2f}억에서 선정 기준별 결과. 경사 기준과 통행량 기준은 값이 큰 구간부터 예산이 찰 때까지 담았습니다. "
        "하류 전이위험은 위험경계마다 하류 구간의 유동인구와 미끄러짐 확률을 곱해 더한 값입니다.")
tb["색"] = tb["선정 기준"].map(lambda s: next((k for k in PLAN_COLORS if s.startswith(k)), "제안"))
order = list(tb["선정 기준"])
colr = alt.Color("색:N", scale=alt.Scale(domain=list(PLAN_COLORS), range=list(PLAN_COLORS.values())), legend=None)
b = st.columns(2)
for col, f, fmt in zip(b, ["경사위험 방지", "위험경계"], [",.0f", "d"]):
    base = alt.Chart(tb).encode(y=alt.Y("선정 기준:N", sort=order, title=None),
                                x=alt.X(f"{f}:Q", title=f + (" (건)" if f == "경사위험 방지" else " (곳)")),
                                color=colr)
    col.altair_chart((base.mark_bar(cornerRadiusEnd=4, height=20)
                      + base.mark_text(align="left", dx=5, color=INK, fontSize=11)
                      .encode(text=alt.Text(f"{f}:Q", format=fmt)))
                     .properties(height=190), use_container_width=True)
_fig(3, "선정 기준별 경사위험 방지(왼쪽)와 위험경계(오른쪽). 제안 모형은 오른쪽 막대가 짧으면서 왼쪽 막대는 위험×통행량에 가깝습니다.")

# ── 4. 민감도 분석 ───────────────────────────────────────────────────
st.header("4. 민감도 분석")
lo, up = summ.at[B, "하한δ"], summ.at[B, "상한δ"]
st.markdown(
    "예산과 전이위험 가중치 δ를 함께 바꿔 가며 경사위험 방지와 하류 전이위험 억제의 균형점을 찾습니다. 예산선마다 두 지표의 "
    "파레토 프런트를 그리고, 프런트가 꺾이는 **파레토 전환점을 δ 하한**, 경사위험 방지가 5% 줄어드는 지점을 **상한**으로 둡니다. "
    + (f"예산 {B/1e8:,.2f}억에서 이 범위는 **δ = {lo:g} ~ {up:g}** 입니다." if lo <= up else
       f"예산 {B/1e8:,.2f}억에서는 파레토 전환점이 **δ = {lo:g}**로, 편익 5% 손실 지점(δ = {up:g})보다 큽니다. "
       "예산이 클수록 전이위험을 충분히 줄이려면 더 큰 δ가 필요합니다."))
summ_df = R.grid_summary(gdf, "감소%_하류통행")
s = st.columns([1.35, 1])
with s[0]:
    st.altair_chart(V.heatmap(gdf, summ_df, "감소%_하류통행", sel=(B, dv), height=360), use_container_width=True)
with s[1]:
    st.altair_chart(V.band(summ_df, cur["spent_won"] / 1e8, height=360), use_container_width=True)
_fig(4, "예산 × δ 전수 탐색. 왼쪽 칸의 색은 하류 전이위험 감소율(δ = 0 대비)이며, 진한 테두리는 예산선별 파레토 전환점(δ 하한), "
        "점선 테두리는 편익 5% 손실 이내 최대 δ(상한), 흰 점은 위에서 고른 배치입니다. 오른쪽은 예산별 권장 δ 범위이고 "
        "세로 점선은 현행 투입액입니다.")

_footer()
