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
from utils.risk import obs_risk  # noqa: E402

C_BG = [175, 184, 197, 120]
C_HEAT = [31, 111, 235, 235]
C_SEL = [224, 103, 74, 245]
C_BND = [33, 41, 66]        # 경계쌍 — 위험(빨강 계열)·열선(파랑)과 겹치지 않는 진한 남색
C_DONG = [80, 90, 110, 170]
#: 경계쌍 현장 사진 — 하류 구간 link_id 이름으로 넣으면 시연 화면에 함께 표시된다 (예: 33021.jpg)
PHOTO_DIR = APP_ROOT / "docs" / "demo_photos"
#: 로드뷰가 가장 가까운 다른 도로를 보여 주는 지점 — 사진 아래에 알린다
PHOTO_NOTE = {"26724": "가장 가까운 로드뷰 지점이 인접 터널 구간이라 실제 골목과 다를 수 있습니다."}
_BLANK = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
#: 설치 단가 상한 — 용산구 2026년 도로 열선 8곳 1.3 km 16억 원(서울신문 2026.2.27)
UNIT_HIGH_WON = 16e8 / 1300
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
.rp-meta {border:1px solid #E6E9EE; border-radius:6px; padding:0.2rem 0.9rem; margin:0.4rem 0 1.1rem 0;}
.rp-meta table {width:100%; border-collapse:collapse; font-size:0.86rem; border:none !important;}
.rp-meta th, .rp-meta td {border-left:none !important; border-right:none !important; background:none !important;}
.rp-meta th {color:#5B6576; font-weight:600; text-align:left; width:7.5rem; padding:0.38rem 0.6rem 0.38rem 0; vertical-align:top; white-space:nowrap;}
.rp-meta td {color:#2B3348; padding:0.38rem 0; border-bottom:0;}
.rp-meta tr + tr th, .rp-meta tr + tr td {border-top:1px solid #F0F2F5;}
.rp-meta .src {color:#8A93A3;}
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


@st.cache_resource(show_spinner="서울 전역 경계쌍 계산 중...")
def _seoul_overview():
    """서울 전역 — 현행 열선 링크 경로와 경계쌍 하류 지점 (발표자료 분석·01과 같은 정의).
    경계쌍 = 상·하류 모두 골목길, 낙차 2 m 이상, 상류에만 열선이 있는 인접쌍."""
    files = R.find_seoul_files([R.PROJECT_ROOT])
    L, E, geom = R.load_seoul(files)
    z = L.z.to_numpy(); rt = L.road_type.to_numpy()
    ht = L.heat.fillna(False).to_numpy().astype(bool)
    ok = ~pd.isna(z) & ~pd.isna(L.slope_pct.to_numpy()) & (L.dist_m.fillna(0).to_numpy() > 0)
    uu = np.concatenate([E.u.values, E.v.values]); vv = np.concatenate([E.v.values, E.u.values])
    m = ok[uu] & ok[vv] & (z[uu] - z[vv] >= 2.0)
    uu, vv = uu[m], vv[m]
    pop = (rt[uu] == "골목길") & (rt[vv] == "골목길") & ht[uu]
    bnd = pop & ~ht[vv]
    down = L.iloc[np.unique(vv[bnd])]
    pts = [{"p": [float(a), float(b)], "title": "경계쌍 하류", "body": f"{g}"}
           for a, b, g in zip(down.lon, down.lat, down.gu)]
    heat_rows = []
    for lid in L.loc[ht, "link_id"].astype(str):
        if geom is not None and lid in geom.index:
            g = geom.loc[lid]
            heat_rows.append({"path": [[float(x), float(y)] for x, y in zip(g["xs"], g["ys"])],
                              "color": C_HEAT, "width": 2, "title": "현행 열선", "body": ""})
    return {"n_pop": int(pop.sum()), "n_bnd": int(bnd.sum()), "n_down": len(down),
            "pts": pts, "heat": heat_rows}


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


def _photo_file(lid: str):
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        f = PHOTO_DIR / f"{lid}{ext}"
        if f.exists():
            return f
    return None


@st.cache_data(show_spinner=False)
def _thumb(lid: str) -> str | None:
    """툴팁용 작은 사진(data URI). 사진이 없으면 None."""
    f = _photo_file(lid)
    if f is None:
        return None
    from io import BytesIO
    from PIL import Image
    im = Image.open(f).convert("RGB")
    im.thumbnail((300, 300))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=72)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _boundary_layers(G, pairs, lid) -> list[pdk.Layer]:
    """경계쌍(위험경계)의 하류 지점. 삼각형은 상류 구간에서 하류 구간으로 향하는 방향.
    현장 사진(docs/demo_photos/<하류 구간>.jpg)이 있으면 툴팁에 함께 보인다."""
    if not pairs:
        return []
    rows = []
    for i, j in pairs:
        a, b = G.nodes[i], G.nodes[j]
        dx = (b["lon"] - a["lon"]) * math.cos(math.radians(b["lat"]))
        dy = b["lat"] - a["lat"]
        bearing = math.degrees(math.atan2(dx, dy))          # 북쪽 기준 시계 방향
        s = b.get("slope_pct")
        dlid = str(b.get("link_id") or j)
        drop = (a.get("z") or 0) - (b.get("z") or 0)
        risk = obs_risk(s) if s is not None else None
        th = _thumb(dlid)
        rows.append({"p": [b["lon"], b["lat"]], "angle": -bearing, "icon": _ARROW_ICON,
                     "title": f"경계쌍 하류 · {b.get('dong') or '-'}",
                     "body": f"낙차 {drop:.1f} m · 하류 경사 {'-' if s is None else f'{s:.1f}'}% · "
                             f"미끄러질 확률 {'-' if risk is None else f'{risk:.3f}'}",
                     "photo": th or _BLANK, "pw": 260 if th else 0,
                     "lid": dlid, "dong": b.get("dong") or "-", "drop": round(drop, 1),
                     "slope": None if s is None else round(s, 1),
                     "risk": None if risk is None else round(risk, 3),
                     "lat": b["lat"], "lon": b["lon"]})
    return [pdk.Layer("IconLayer", rows, id=f"{lid}-p", get_position="p", get_icon="icon",
                      get_angle="angle", get_size=20, size_units='"pixels"', pickable=True)]


def _deck(G, polys, layers, height=430, zoom=13.7) -> pdk.Deck:
    lat = float(np.mean([G.nodes[n]["lat"] for n in G.nodes()]))
    lon = float(np.mean([G.nodes[n]["lon"] for n in G.nodes()]))
    dl = [{"polygon": r.tolist()} for (g, d), rings in polys.items()
          if g == R.PRESET_GU and d in R.PRESET_DONGS for r in rings]
    layers = [pdk.Layer("PolygonLayer", dl, id="dong", get_polygon="polygon", filled=False,
                        stroked=True, get_line_color=C_DONG, line_width_min_pixels=1.5)] + layers
    for ly in layers:
        if isinstance(getattr(ly, "data", None), list):
            for r in ly.data:
                if isinstance(r, dict):
                    r.setdefault("title", ""); r.setdefault("body", "")
                    r.setdefault("photo", _BLANK); r.setdefault("pw", 0)
    tip = {"html": "<b>{title}</b><br/>{body}<br/><img src='{photo}' width='{pw}' "
                   "style='margin-top:6px;border-radius:4px'/>",
           "style": {"fontSize": "12px", "maxWidth": "300px"}}
    view = pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom)
    if basemap.is_offline(st.session_state):
        return pdk.Deck(layers=basemap.offline_layers() + layers, initial_view_state=view,
                        map_provider=None, map_style=None, tooltip=tip, height=height)
    return pdk.Deck(layers=layers, initial_view_state=view, map_provider="carto",
                    map_style=pdk.map_styles.CARTO_LIGHT, tooltip=tip, height=height)


def _bounds(ctx, S) -> list[tuple]:
    return [(i, j) for (i, j) in ctx.D_all if i in S and j not in S]


@st.dialog("경계쌍 하류 현장", width="large")
def _boundary_popup(o: dict):
    """지도에서 누른 경계쌍 — 로드뷰 사진과 수치."""
    st.markdown(f"**{o['dong']}** · 구간 {o['lid']}")
    f = _photo_file(o["lid"])
    if f is not None:
        st.image(str(f), use_container_width=True)
        if o["lid"] in PHOTO_NOTE:
            st.caption(PHOTO_NOTE[o["lid"]])
    else:
        st.info("이 지점은 현장 사진이 없습니다.")
    c = st.columns(3)
    _metric(c[0], "낙차", f"{o['drop']} m", "상류 열선 구간 → 하류")
    _metric(c[1], "하류 경사", "-" if o["slope"] is None else f"{o['slope']}%")
    _metric(c[2], "미끄러질 확률", "-" if o["risk"] is None else f"{o['risk']}")
    st.link_button("카카오맵 로드뷰에서 보기",
                   f"https://map.kakao.com/link/roadview/{o['lat']:.6f},{o['lon']:.6f}",
                   use_container_width=True)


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

PHASES = ["① 현행 진단", "② 최적 배치"]
try:
    phase = st.segmented_control("단계", PHASES, default=PHASES[0], required=True, key="demo_phase",
                                 label_visibility="collapsed")
except TypeError:   # 구버전 Streamlit
    phase = st.radio("단계", PHASES, horizontal=True, key="demo_phase", label_visibility="collapsed")

if phase == PHASES[0]:
    def _r(k, v, src=""):
        return f"<tr><th>{k}</th><td>{v}" + (f" <span class='src'>· {src}</span>" if src else "") + "</td></tr>"
    st.markdown("<div class='rp-meta'><table>" + "".join([
        _r("대상 지역", "서울 성북구 정릉2동 · 정릉3동 · 성북동 · 돈암2동", "행정동 경계 2023.7"),
        _r("분석 단위", f"도로링크 {G.number_of_nodes():,}개 · 후보 골목길 {len(ctx.cand):,}구간 · "
                      f"낙차 2 m 이상 인접쌍 {len(ctx.D_all):,}쌍"),
        _r("열선 설치", f"현행 골목길 열선 {len(cur_links)}구간",
           "서울시 자치구별 도로열선 설치 현황(2026.5) · VWorld 지오코딩으로 링크 매칭"),
        _r("경사 · 표고", "링크 양 끝 표고차 ÷ 길이", "국토지리정보원 수치지형도 1:1,000 등고선 · IDW 보간"),
        _r("유동인구", "평일 06~11시 · 도로링크 합산", "서울시 10 m 도로구간 추정 유동인구 B030(2016.12)"),
        _r("미끄러질 확률", "P(MAA &lt; 경사) 경험분포", "WinterLab 빙판 보행 58세션 · Dadkhah et al.(2026)"),
    ]) + "</table></div>", unsafe_allow_html=True)
    k = st.columns(4)
    _metric(k[0], "위험군 골목길", f"{steep.length_m.sum()/1000:,.1f} km",
            f"경사 5.56% 이상 · 골목길의 {100*steep.length_m.sum()/max(gm.length_m.sum(),1):.0f}%")
    _metric(k[1], "위험군 골목길 커버리지", f"{100*steep[steep.heat].length_m.sum()/max(steep.length_m.sum(),1):.1f}%",
            "현행 열선 기준")
    _metric(k[2], "현행 경계쌍", f"{cur['boundary']}곳", "열선 위 · 미설치 아래")
    _metric(k[3], "현행 경사위험 방지", f"{cur['benefit']:,.1f}건", f"현행 열선 {len(cur_links)}구간")

    # ── 1. 현행 열선 실태 ─────────────────────────────────────────────────
    st.header("1. 현행 열선 실태")
    k2 = st.columns(3)
    sv0 = _seoul_overview()
    _metric(k2[0], "서울 전역 경계쌍", f"{sv0['n_bnd']:,}곳",
            f"상류 설치쌍 {sv0['n_pop']:,}쌍 중 {100*sv0['n_bnd']/max(sv0['n_pop'],1):.1f}%")
    _metric(k2[1], "경계 하류 평균 경사", "7.18%", "일반 골목길 3.99%의 1.80배")
    _metric(k2[2], "경계 하류 미끄러질 확률", "0.428", "일반 골목길 0.278의 1.54배")
    sv = _seoul_overview()
    gu_polys, gu_labels = basemap._gu_rows()
    tgt = [{"polygon": r.tolist()} for (g, d), rings in polys.items()
           if g == R.PRESET_GU and d in R.PRESET_DONGS for r in rings]
    seoul_layers = [
        pdk.Layer("PolygonLayer", gu_polys, id="sv-gu", get_polygon="polygon", filled=False, stroked=True,
                  get_line_color=[120, 130, 150, 230], line_width_min_pixels=1.3),
        pdk.Layer("PolygonLayer", tgt, id="sv-tgt", get_polygon="polygon", filled=True, stroked=True,
                  get_fill_color=[224, 103, 74, 70], get_line_color=[194, 59, 34, 255], line_width_min_pixels=2),
        _path_layer(sv["heat"], "sv-heat"),
        pdk.Layer("ScatterplotLayer", sv["pts"], id="sv-bnd", get_position="p", get_radius=2,
                  radius_units='"pixels"', radius_max_pixels=2.5, get_fill_color=C_BND + [190],
                  stroked=False, pickable=True),
    ]
    sview = pdk.ViewState(latitude=37.5636, longitude=126.9869, zoom=10.35)
    tip = {"html": "<b>{title}</b><br/>{body}", "style": {"fontSize": "12px"}}
    if basemap.is_offline(st.session_state):
        sdeck = pdk.Deck(layers=basemap.offline_layers(labels=False) + seoul_layers, initial_view_state=sview,
                         map_provider=None, map_style=None, tooltip=tip, height=520)
    else:
        sdeck = pdk.Deck(layers=seoul_layers, initial_view_state=sview, map_provider="carto",
                         map_style=pdk.map_styles.CARTO_LIGHT, tooltip=tip, height=520)
    st.pydeck_chart(sdeck, use_container_width=True)
    _fig(1, f"서울 전역 · 파란 선: 현행 열선 · 남색 점: 경계쌍 하류 {sv['n_down']:,}곳(경계쌍 {sv['n_bnd']:,}쌍) · "
            "주황 영역: 대상지 4개 동")

    risk_of = dict(zip(rt.link_id, rt.risk))
    _rk = lambda n: risk_of.get(str(G.nodes[n].get("link_id") or n))  # noqa: E731
    layers = [
        _path_layer(_paths(G, geom, golmok, lambda n: _ramp(_rk(n)), 2.5), "risk"),
        _path_layer(_dash_rows(_paths(G, geom, heat, C_HEAT, 5, "현행 열선")), "heat"),
        *_boundary_layers(G, _bounds(ctx, cur_links), "cur"),
    ]
    try:
        ev = st.pydeck_chart(_deck(G, polys, layers, 480), use_container_width=True,
                             on_select="rerun", selection_mode="single-object", key="cur_map")
    except TypeError:   # 구버전 Streamlit — 클릭 선택 없음
        ev = None
        st.pydeck_chart(_deck(G, polys, layers, 480), use_container_width=True)
    _fig(2, "대상지 4개 동 · 골목길: 미끄러질 확률 P(MAA &lt; 경사), 어두울수록 높음 · 파란 점선: 현행 열선 · 남색 원: 경계쌍 하류, 삼각형 = 흐름 방향 · 사진: 카카오맵 로드뷰")

    sel = ev.selection.get("objects", {}).get("cur-p", []) if ev is not None and hasattr(ev, "selection") else []
    if sel:
        o = sel[0]
        if st.session_state.get("_shown_bnd") != o["lid"]:    # 같은 원을 다시 그릴 때마다 열리지 않게
            st.session_state["_shown_bnd"] = o["lid"]
            _boundary_popup(o)
    else:
        st.session_state.pop("_shown_bnd", None)
        st.caption("남색 원에 마우스를 올리면 현장 사진이 보이고, 누르면 사진과 수치가 창으로 열립니다.")

    # ── 2. 전면 설치 시 규모 ────────────────────────────────────────
    st.header("2. 위험군 골목길 전면 설치 시")
    un = steep[~steep.heat]
    un_m = float(un.length_m.sum())
    cur_m = float(cur["length_m"]) or 1.0
    lo_won, hi_won = un_m * R.M.COST_PER_M, un_m * UNIT_HIGH_WON
    k3 = st.columns(4)
    _metric(k3[0], "현행 열선 대비 길이", f"{un_m / cur_m:.1f}배", f"현행 골목 열선 {cur_m/1000:,.2f} km")
    _metric(k3[1], "열선 미설치 위험군 골목길", f"{un_m/1000:,.1f} km", f"{len(un):,}구간")
    _metric(k3[2], "설치비 (추정)", f"{lo_won/1e8:,.0f}억 ~ {hi_won/1e8:,.0f}억",
            f"m당 {R.M.COST_PER_M/1e4:,.0f}만 ~ {UNIT_HIGH_WON/1e4:,.0f}만 원")
    _metric(k3[3], "연간 전기료 (추정)", f"{un_m / 1700 * 0.4:,.1f}억", "1.7 km당 4천만 원")
    _tbl(1, "단가: 발표자료·은평시민신문(2023) 1.7 km 15억 원(3 m 1개 차로) ~ 용산구 2026년 사업 1.3 km 16억 원(서울신문). 전기료: 1.7 km당 연 4천만 원(은평시민신문 2023).")
    st.stop()

if gdf is None:
    st.warning("미리 계산한 전수 탐색 결과(data/sensitivity_grid.parquet)가 없어 2~4절을 표시할 수 없습니다.")
    st.stop()

# ── 2. 최적 배치 ─────────────────────────────────────────────────────
st.header("3. 최적 배치")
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

m = st.columns(2)
for col, (lab, S, r, key) in zip(m, [("위험×통행량 (δ = 0)", S0, r0, "a"), (f"제안 δ = {dv:g}", S1, r1, "b")]):
    with col:
        st.markdown(f"**{lab}**")
        q = st.columns(3)
        _metric(q[0], "경사위험 방지", f"{r['경사위험방지']:,.1f}",
                f"현행 대비 {r['경사위험방지']/max(cur['benefit'],1e-9):.1f}배"
                + ("" if key == "a" else f" · δ=0 대비 −{r['편익손실%']:.1f}%"))
        _metric(q[1], "위험경계", f"{int(r['위험경계'])}곳",
                good=f"{int(r['위험경계']) - cur['boundary']:+d}곳 (현행 {cur['boundary']}곳 대비)")
        _metric(q[2], "선정 구간", f"{int(r['선정'])}곳", f"{r['연장m']/1000:,.2f} km")
        ly = [_path_layer(_paths(G, geom, golmok, C_BG, 1.5), f"bg{key}"),
              _path_layer(_paths(G, geom, S, C_SEL, 6, "선정 구간"), f"sel{key}"),
              *_boundary_layers(G, _bounds(ctx, S), f"b{key}")]
        st.pydeck_chart(_deck(G, polys, ly, 420, 13.8), use_container_width=True)
_fig(3, "주황: 열선 선정 구간 · 남색 원: 남는 위험경계의 하류, 삼각형 = 흐름 방향")

# ── 3. 전략별 비교 ───────────────────────────────────────────────────
st.header("4. 전략별 비교")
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
_tbl(2, f"예산 {B/1e8:,.2f}억, 선정 기준별 결과 (경사·통행량 기준은 값이 큰 순으로 예산까지 선정)")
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
_fig(4, "선정 기준별 경사위험 방지(좌측)와 위험경계(우측)")

# ── 4. 민감도 분석 ───────────────────────────────────────────────────
st.header("5. 민감도 분석")
lo, up = summ.at[B, "하한δ"], summ.at[B, "상한δ"]
k4 = st.columns(4)
_metric(k4[0], "δ 하한 (파레토 전환점)", f"{lo:g}", f"예산 {B/1e8:,.2f}억")
_metric(k4[1], "δ 상한 (편익 5% 손실)", f"{up:g}", f"예산 {B/1e8:,.2f}억")
_metric(k4[2], f"편익 손실 (δ = {dv:g})", f"{r1['편익손실%']:.1f}%", "δ = 0 대비")
_metric(k4[3], f"하류 전이위험 감소 (δ = {dv:g})", f"{r1['감소%_하류통행']:.1f}%", "δ = 0 대비")
summ_df = R.grid_summary(gdf, "감소%_하류통행")
s = st.columns([1.35, 1])
with s[0]:
    st.altair_chart(V.heatmap(gdf, summ_df, "감소%_하류통행", sel=(B, dv), height=360), use_container_width=True)
with s[1]:
    st.altair_chart(V.band(summ_df, cur["spent_won"] / 1e8, height=360), use_container_width=True)
_fig(5, "좌측: 하류 전이위험 감소율(δ = 0 대비) · 진한 테두리 = δ 하한 · 점선 = δ 상한 · 흰 점 = 선택 · "
        "우측: 예산별 권장 δ 범위, 세로 점선 = 현행 투입액")

_footer()
