"""시연 — 보고서 형식. 발표 대상지(성북구 정릉2·정릉3·성북·돈암2동)의 현행 실태 → 최적 배치 → 전략별 비교 → 민감도 분석.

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
import os  # noqa: E402

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pydeck as pdk  # noqa: E402
import streamlit as st  # noqa: E402

from utils import basemap  # noqa: E402
from utils import region as R  # noqa: E402
from utils import sensitivity_viz as V  # noqa: E402
from utils.risk import obs_risk  # noqa: E402
from utils.fmt import d3, num as fv  # noqa: E402  (num 은 함수 인자 이름과 겹쳐 fv 로)
from utils.fmt import (U_CASE, U_DROP, U_EOK, U_KM, U_M, U_MANWON, U_PCT, U_PCT0,  # noqa: E402
                       U_PROB, U_X, U_X2, U_FLOW)

C_BG = [175, 184, 197, 120]
C_HEAT = [31, 111, 235, 235]
C_SEL = [224, 103, 74, 245]
C_BND = [33, 41, 66]        # 경계쌍 — 위험(빨강 계열)·열선(파랑)과 겹치지 않는 진한 남색
C_DONG = [80, 90, 110, 170]
#: 경계쌍 현장 사진 — 하류 구간 link_id 이름으로 넣으면 시연 화면에 함께 표시된다 (예: 33021.jpg)
PHOTO_DIR = APP_ROOT / "docs" / "demo_photos"
#: 로드뷰가 가장 가까운 다른 도로를 보여 주는 지점 — 사진 아래에 알린다
PHOTO_NOTE = {"26724": "최근접 로드뷰 지점이 인접 터널 구간으로, 실제 골목과 상이할 수 있음."}
_BLANK = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
#: 설치 단가 상한 — 용산구 2026년 도로 열선 8곳 1.3 km 16억 원(서울신문 2026.2.27)
UNIT_HIGH_WON = 16e8 / 1300
INK = "#2B3348"
# 차트 색 — 역할별로 한 가지씩 (지도와 같은 뜻)
#   현행 열선·현행 = 파랑, 제안·선정·추가 = 주황, 위험(미끄러질 확률·위험군) = 적갈, 경계 하류 = 남색,
#   비교 기준(경사·통행량·위험×통행량) = 황토·청록·보라, 미설치·일반·배경 = 연회색
COL_HEAT, COL_SEL, COL_RISK, COL_BND = "#1F6FEB", "#E0674A", "#B4401F", "#2E3A59"
COL_SLOPE, COL_FLOW, COL_EF, COL_MUTED, COL_RULE = "#C9952B", "#2E7D6B", "#7A4FB5", "#D5DAE1", "#8A93A3"
COL_NOW, COL_PRIMARY = "#9AA3B0", "#C23B22"     # 현행(비교 기준선) · 앱 주색
# 전략 비교 — 비교 대상은 회색 단계, 제안만 주색
PLAN_COLORS = {"현행 실제": "#C9CFD8", "경사 기준": "#AEB6C2", "통행량 기준": "#8A93A3",
               "위험×통행량": "#5E6878", "제안": "#C23B22"}


def _alt_theme():
    """모든 차트 공통 — 글꼴, 축·격자·범례를 연하게."""
    lab = {"labelColor": "#5B6576", "titleColor": "#5B6576", "labelFontSize": 11, "titleFontSize": 12,
           "titleFontWeight": 400}
    return {"config": {
        "font": "Pretendard, 'Noto Sans KR', 'Apple SD Gothic Neo', sans-serif",
        "view": {"stroke": None},
        "axis": {**lab, "gridColor": "#EEF1F5", "domainColor": "#D5DAE1", "tickColor": "#D5DAE1"},
        "legend": {"labelColor": "#5B6576", "labelFontSize": 12, "titleColor": "#5B6576", "symbolSize": 90},
        "title": {"color": INK, "fontSize": 13, "fontWeight": 600, "anchor": "start"},
        "bar": {"cornerRadiusEnd": 3},
        "line": {"strokeWidth": 2.2},
    }}


try:                                                # altair 5.5+ / 6
    alt.theme.register("road_demo", enable=True)(_alt_theme)
except Exception:
    try:                                            # altair 5.0~5.4
        alt.themes.register("road_demo", _alt_theme)
        alt.themes.enable("road_demo")
    except Exception:                               # 그 밖 — 기본 테마로 그린다
        pass

CSS = """
<style>
.block-container {max-width: 1240px; padding-top: 4rem;}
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
.ds-grid {display:grid; grid-template-columns:repeat(3, 1fr); gap:0.7rem; margin:0.6rem 0 0.9rem 0;}
.ds-card {border:1px solid #E6E9EE; border-radius:8px; padding:0.75rem 0.85rem; background:#FFFFFF;}
.ds-head {display:flex; justify-content:space-between; align-items:center; color:#2B3348; font-size:0.95rem;}
.ds-badge {white-space:nowrap; flex-shrink:0; margin-left:0.4rem; font-size:0.75rem; font-weight:600; padding:0.08rem 0.5rem; border-radius:10px;}
.ds-badge.ok {background:#E6F4EA; color:#1E7B3A;}
.ds-badge.need {background:#FDECE6; color:#B4401F;}
.ds-body {color:#2B3348; font-size:0.84rem; margin:0.35rem 0 0.45rem 0;}
.ds-src {color:#8A93A3; font-size:0.76rem; line-height:1.5;}
.ds-src a {color:#C23B22; text-decoration:none; font-weight:600;}
.stDialog, [data-testid="stDialog"] {background-color:rgba(17,22,33,0.55) !important;
              backdrop-filter:blur(4px); -webkit-backdrop-filter:blur(4px);}
[class*="st-key-pcard_"], [class*="st-key-clcard_"] {position:relative; cursor:pointer;}
[class*="st-key-clcard_"]:hover {background:#F6F7F9;}
[class*="st-key-clbtn_"] {position:absolute !important; inset:0; width:100% !important; height:100% !important; z-index:5; margin:0 !important;}
[class*="st-key-clbtn_"] div, [class*="st-key-clbtn_"] button {width:100% !important; height:100% !important;}
[class*="st-key-clbtn_"] button {opacity:0; cursor:pointer;}
[class*="st-key-pcard_"]:hover img {filter:brightness(0.9);}
[class*="st-key-pbtn_"] {position:absolute !important; inset:0; width:100% !important; height:100% !important; z-index:5; margin:0 !important;}
[class*="st-key-pbtn_"] div, [class*="st-key-pbtn_"] button {width:100% !important; height:100% !important;}
[class*="st-key-pbtn_"] button {opacity:0; cursor:pointer;}
.ip {position:relative; display:inline-block; color:#8A93A3; cursor:help; font-size:0.85em; margin-left:0.15rem;}
.ip .ip-box {visibility:hidden; opacity:0; position:absolute; left:50%; bottom:130%; transform:translateX(-50%);
  width:max-content; max-width:360px; white-space:pre-line; background:#2B3348; color:#fff; font-size:0.78rem;
  line-height:1.45; padding:0.5rem 0.65rem; border-radius:6px; z-index:50; transition:opacity .12s; font-weight:400;}
.ip:hover .ip-box, .ip:focus .ip-box {visibility:visible; opacity:1;}
.sk-wrap {margin:1.2rem 0 2rem 0;}
.sk {background:linear-gradient(90deg,#EEF1F5 25%,#F7F8FA 37%,#EEF1F5 63%); background-size:400% 100%;
     animation:sk 1.3s ease infinite; border-radius:8px;}
.sk-h {height:26px; width:38%; margin-bottom:1.1rem;}
.sk-row {display:flex; gap:1.2rem; margin-bottom:1.1rem;}
.sk-m {height:76px; flex:1;}
.sk-map {height:420px; width:100%;}
.sk-note {color:#8A93A3; font-size:0.8rem; margin-top:0.6rem;}
@keyframes sk {0% {background-position:100% 50%} 100% {background-position:0 50%}}
.stImage img, [data-testid="stImage"] img, [data-testid="stImageContainer"] img {aspect-ratio:1.6/1; object-fit:cover;
  background:linear-gradient(90deg,#EEF1F5 25%,#F7F8FA 37%,#EEF1F5 63%); background-size:400% 100%;
  animation:sk 1.3s ease infinite;}
#vg-tooltip-element table tr td.key, #vg-tooltip-element td.key {text-align:left !important;}
[class*="st-key-demo_dongpop_"] > div > button, [class*="st-key-demo_dongpop_"] button[data-testid] {justify-content:space-between; padding-left:0.75rem;}
[class*="st-key-demo_dongpop_"] button [data-testid="stMarkdownContainer"] {text-align:left; flex:1;}
[class*="st-key-rec_"] button {justify-content:flex-start; text-align:left; padding:0.45rem 0.8rem;}
[class*="st-key-rec_"] button > div, [class*="st-key-rec_"] button [data-testid="stMarkdownContainer"] {justify-content:flex-start; text-align:left; width:100%;}
[class*="st-key-rec_"] button p {font-size:0.82rem; line-height:1.4; text-align:left;}
.ds-name {font-weight:600; color:#2B3348; font-size:0.9rem;}
.ds-link {font-size:0.85rem; color:#5B6576 !important; text-decoration:none;}
.st-key-need_heat button p, .st-key-need_slope button p, .st-key-need_icing button p, .st-key-need_flow button p
  {color:#C23B22; font-weight:600; font-size:0.8rem;}
.sb-note {color:#8A93A3; font-size:0.78rem; margin:-0.55rem 0 0.6rem 0.15rem;}
.sb-badges {margin:-0.35rem 0 0.75rem 0.1rem;}
.sb-badge {display:inline-block; font-size:0.74rem; padding:0.06rem 0.5rem; margin:0.12rem 0.25rem 0 0;
           border-radius:10px; background:#EEF1F5; color:#2B3348;}
.sb-badge.ok {background:#E6F4EA; color:#1E7B3A;}
.sb-badge.need {background:#FDECE6; color:#B4401F;}
.sb-badge.on {background:#FBE3DC; color:#A3361B; font-weight:600;}
.st-ok {color:#8A93A3; font-size:0.82rem;}
.st-need {color:#B4401F; font-size:0.82rem; border-bottom:1px dotted #B4401F; cursor:help;}
.ds-rows table {width:100%; border-collapse:collapse; font-size:0.86rem; border:none !important; margin:0.2rem 0 0.9rem 0;}
.ds-rows th, .ds-rows td {border:none !important; border-bottom:1px solid #F0F2F5 !important; padding:0.45rem 0.4rem; background:none !important;}
.ds-rows th {color:#2B3348; text-align:left; font-weight:600; white-space:nowrap;}
.ds-rows td {color:#5B6576;}
.ds-rows a {color:#5B6576; text-decoration:none; white-space:nowrap;}
.ds-rows a:hover {color:#C23B22;}
[data-testid="stMultiSelect"] span[data-tag] {background-color:#EEF1F5 !important; color:#5B6576 !important;
              border:none !important; border-radius:10px;}
[data-testid="stMultiSelect"] span[data-tag] span {color:#5B6576 !important;}
[data-testid="stMultiSelect"] span[data-tag] svg {fill:#8A93A3 !important; color:#8A93A3 !important;}
.dong-badge {display:inline-block; font-size:0.74rem; font-weight:500; color:#5B6576; background:#EEF1F5;
              border-radius:10px; padding:0.02rem 0.5rem; margin:0 0.2rem 0.1rem 0; letter-spacing:0;}
.tr-box {margin:0.4rem 0 1.2rem 0; font-size:0.95rem;}
.tr-head {background:#2E3A59; color:#fff; text-align:center; font-weight:700; padding:0.55rem;}
.tr-top {display:flex; gap:2rem; align-items:center; border:1px solid #C9D2E0; background:#F4F7FB; padding:0.9rem 1.6rem; margin-bottom:0.8rem;}
.rp-src-line {font-size:0.82rem; color:#5B6576; margin:0.2rem 0 1rem 0;}
.rp-src-line .sep {color:#C9CFD8; margin:0 0.5rem;}
.tr-mul {font-size:0.85rem; color:#4A5568; text-align:center;}
.tr-mul b {display:block; font-size:1.5rem; color:#1F2A44;}
.tr-big b {display:block; font-size:2.1rem; color:#1F2A44; line-height:1.1;}
.tr-big span {color:#4A5568; font-size:0.85rem;}
.tr-top ul {margin:0; padding-left:1.1rem; color:#1F2A44;}
.tr-tbl {width:100%; border-collapse:collapse; text-align:center;}
.tr-tbl th {background:#2E3A59; color:#fff; padding:0.55rem; border:1px solid #C9D2E0; font-weight:600;}
.tr-tbl td {padding:0.55rem; border:1px solid #D5DCE6;}
.tr-tbl td.x {background:#EEF1F5;}
.tr-tbl th.x {background:#2E3A59;}
.tr-tbl tr.hl td {background:#EEF1F5; font-weight:700;}
.tr-foot {border:2px solid #E3E7EE; background:#F7F8FA; text-align:center; padding:0.6rem; margin-top:0.8rem; font-size:0.85rem;}
.rp-src {color:#8A93A3; font-size:0.8rem; line-height:1.6; border-top:1px solid #E6E9EE; padding-top:0.8rem; margin-top:2rem;}
</style>
"""


# ══════════════════════════════════════════════════════════════════════
# 데이터 (발표 대상지 · 앱 기본 설정)
# ══════════════════════════════════════════════════════════════════════
# 계산 결과 파일 캐시 — 시연 때 다시 계산하지 않도록 data/demo_cache/ 에 저장해 두고 저장소에 함께 올린다.
# 자료나 모형이 바뀌면 CACHE_VER 를 올리거나 폴더를 지우면 처음 볼 때 다시 계산된다.
CACHE_DIR = APP_ROOT / "data" / "demo_cache"
CACHE_VER = "v1"


def _disk_cache(fn):
    import functools
    import hashlib
    import pickle

    @functools.wraps(fn)
    def wrap(*args):
        key = hashlib.md5(repr((CACHE_VER, fn.__name__, args)).encode()).hexdigest()[:16]
        f = CACHE_DIR / f"{fn.__name__}_{key}.pkl"
        if f.exists():
            try:
                return pickle.loads(f.read_bytes())
            except Exception:
                pass
        out = fn(*args)
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            f.write_bytes(pickle.dumps(out))
        except OSError:                     # 읽기 전용 배포 환경 — 메모리 캐시만 쓴다
            pass
        return out
    return wrap


@st.cache_resource(show_spinner=False)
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


@st.cache_resource(show_spinner=False)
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
    gg = (rt[uu] == "골목길") & (rt[vv] == "골목길")
    di = np.unique(vv[bnd])
    gol = np.where((rt == "골목길") & ok)[0]
    oth = np.setdiff1d(gol, di)
    sl = L.slope_pct.to_numpy()
    rk = np.array([obs_risk(v) if v == v else np.nan for v in sl])
    stats = {"n_adj": int(gg.sum()), "n_oth": len(oth),
             "sl_d": float(np.nanmean(sl[di])), "sl_o": float(np.nanmean(sl[oth])),
             "rk_d": float(np.nanmean(rk[di])), "rk_o": float(np.nanmean(rk[oth]))}
    down = L.iloc[di]
    pts = [{"p": [float(a), float(b)], "title": "경계쌍 하류", "body": f"{g}"}
           for a, b, g in zip(down.lon, down.lat, down.gu)]
    heat_rows = []
    for lid in L.loc[ht, "link_id"].astype(str):
        if geom is not None and lid in geom.index:
            g = geom.loc[lid]
            heat_rows.append({"path": [[float(x), float(y)] for x, y in zip(g["xs"], g["ys"])],
                              "color": C_HEAT, "width": 2, "title": "현행 열선", "body": ""})
    return {"n_pop": int(pop.sum()), "n_bnd": int(bnd.sum()), "n_down": len(down),
            "pts": pts, "heat": heat_rows, **stats}


def _row(name, r) -> dict:
    return {"선정 기준": name, "선정": r["n"],
            "평균경사": r["mean_slope"], "평균통행": r["mean_flow"],
            "경사위험 방지": r["benefit"], "위험경계": r["boundary"],
            "하류 전이위험": r["exposure"]}


@st.cache_data(show_spinner=False)
def _greedy_sets(B: float) -> dict:
    """경사 기준 · 통행량 기준 — 값이 큰 순으로 예산이 찰 때까지 담는다 (발표 결과·01)."""
    G, _, _, ctx, _, _ = _load()
    ln = {n: (G.nodes[n].get("length_m") or 0.0) for n in ctx.cand}
    out = {}
    for name, key in (("경사 기준", lambda n: ctx.slope[n]), ("통행량 기준", lambda n: ctx.flow[n])):
        S, spent = set(), 0.0
        for n in sorted(ctx.cand, key=key, reverse=True):
            c = ln[n] * ctx.cfg.cost_per_m
            if spent + c <= B:
                S.add(n)
                spent += c
        out[name] = S
    return out


@st.cache_data(show_spinner=False)
@_disk_cache
def _greedy_rows(B: float) -> list[dict]:
    ctx = _load()[3]
    return [_row(k, R.plan_metrics(ctx, S, B)) for k, S in _greedy_sets(B).items()]


@st.cache_data(show_spinner=False)
@_disk_cache
def _budget_curve(budgets: tuple, picks: tuple) -> pd.DataFrame:
    """예산별 경사위험 방지·위험경계 — 경사/통행량 기준(탐욕), 위험×통행량(δ=0), 제안(δ 하한)."""
    g = _load()[4]
    rows = []
    for B, dpick in zip(budgets, picks):
        for k, r in zip(*[list(_greedy_sets(B)), _greedy_rows(B)]):
            rows.append({"예산": B / 1e8, "기준": k, "경사위험 방지": r["경사위험 방지"], "위험경계": r["위험경계"]})
        line = g[g["_B"] == B]
        for k, d in (("위험×통행량 (δ=0)", 0.0), ("제안 (δ 하한)", dpick)):
            q = line[line["δ"] == d]
            if len(q):
                rows.append({"예산": B / 1e8, "기준": k, "경사위험 방지": float(q.iloc[0]["경사위험방지"]),
                             "위험경계": int(q.iloc[0]["위험경계"])})
    return pd.DataFrame(rows)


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


def _dashed(path: list, on_m: float = 22.0, off_m: float = 16.0) -> list[list]:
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
    out = [dict(r, path=p, dash=True) for r in rows for p in _dashed(r["path"])]
    return out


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
                    "body": f"{a.get('dong') or '-'} · 경사도 {'-' if s is None else f'{s:.1f}'}% · "
                            f"평균 유동인구 {a.get('flow_sum') or 0:.1f}"})
    return out


def _path_layer(data, lid) -> pdk.Layer:
    dash = bool(data) and isinstance(data[0], dict) and data[0].get("dash")
    return pdk.Layer("PathLayer", data=data, id=lid, get_path="path", get_color="color",
                     get_width="width", width_units='"pixels"', width_min_pixels=1,
                     cap_rounded=not dash, joint_rounded=True, pickable=True)   # 점선은 끝을 둥글게 하면 틈이 메워진다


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


PHOTO_RATIO = 1.6     # 로드뷰 캡처(약 2.6 : 1)를 가운데 기준으로 잘라 세로를 늘린 비율 (가로 : 세로)


@st.cache_data(show_spinner=False)
def _photo_bytes(lid: str, max_w: int = 900) -> bytes | None:
    """현장 사진을 가운데 기준으로 PHOTO_RATIO 비율로 잘라 JPEG 바이트로. 사진이 없으면 None."""
    f = _photo_file(lid)
    if f is None:
        return None
    from io import BytesIO
    from PIL import Image
    im = Image.open(f).convert("RGB")
    w, h = im.size
    cw = min(w, int(round(h * PHOTO_RATIO)))
    im = im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=82)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def _thumb(lid: str) -> str | None:
    """툴팁용 작은 사진(data URI). 사진이 없으면 None."""
    b = _photo_bytes(lid, 300)
    return None if b is None else "data:image/jpeg;base64," + base64.b64encode(b).decode()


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
        fl = b.get("flow_sum") if b.get("has_flow") else None          # 하류 구간 유동인구 (B030, 평일 06~11시)
        fl = None if fl is None or pd.isna(fl) else float(fl)
        ef = None if fl is None or risk is None else risk * fl
        th = _thumb(dlid)
        rows.append({"p": [b["lon"], b["lat"]], "angle": -bearing, "icon": _ARROW_ICON,
                     "title": f"경계쌍 하류 · {b.get('dong') or '-'}",
                     "body": f"낙차 {fv(drop, U_DROP)} · 하류 경사도 {'-' if s is None else f'{s:.1f}'}% · "
                             f"낙상 확률 {'-' if risk is None else f'{fv(risk, U_PROB)}'}"
                     ,
                     "body2": "" if fl is None else f"하류 유동인구 {fl:,.1f}" + ("" if ef is None else f" · 기대 미끄러짐 {fv(ef, U_CASE)}"),
                     "photo": th or _BLANK, "pw": 260 if th else 0,
                     "lid": dlid, "dong": b.get("dong") or "-", "drop": round(drop, 1),
                     "slope": None if s is None else round(s, 1),
                     "risk": None if risk is None else round(risk, 3),
                     "lat": b["lat"], "lon": b["lon"],
                     "kind": "경계쌍 하류 (재결빙 위험)",
                     "facts": [["낙차", f"{fv(drop, U_DROP)}", "상류 열선 구간 → 하류"],
                               ["하류 경사도", "-" if s is None else f"{fv(s, U_PCT)}", ""],
                               ["낙상 확률", "-" if risk is None else f"{fv(risk, U_PROB)}", ""]]
                              + ([] if fl is None else [["하류 유동인구", f"{fl:,.1f}", "평일 06~11시"],
                                                        ["기대 미끄러짐", "-" if ef is None else f"{fv(ef, U_CASE)}",
                                                         "낙상 확률 × 유동인구"]])})
    return [pdk.Layer("IconLayer", rows, id=f"{lid}-p", get_position="p", get_icon="icon",
                      get_angle="angle", get_size=20, size_units='"pixels"', pickable=True)]


def _deck(G, outline, layers, height=430, zoom=None, center=None, zoom_off=0.0) -> pdk.Deck:
    """outline: 강조할 지역 경계 링 목록. zoom 을 주지 않으면 지역 크기에 맞춘다."""
    la = np.array([G.nodes[n]["lat"] for n in G.nodes()]); lo = np.array([G.nodes[n]["lon"] for n in G.nodes()])
    lat, lon = (float(np.median(la)), float(np.median(lo))) if center is None else center
    if zoom is None:
        span = max(np.ptp(la), np.ptp(lo) * math.cos(math.radians(lat)), 0.004)
        zoom = float(np.clip(8.6 + math.log2(1 / span), 10.5, 15.5)) + zoom_off
    dl = [{"polygon": [list(map(float, p)) for p in r]} for r in outline]
    layers = [pdk.Layer("PolygonLayer", dl, id="dong", get_polygon="polygon", filled=False,
                        stroked=True, get_line_color=C_DONG, line_width_min_pixels=1.5)] + layers
    for ly in layers:
        if isinstance(getattr(ly, "data", None), list):
            for r in ly.data:
                if isinstance(r, dict):
                    r.setdefault("title", ""); r.setdefault("body", ""); r.setdefault("body2", "")
                    r.setdefault("photo", _BLANK); r.setdefault("pw", 0)
    tip = {"html": "<b>{title}</b><br/>{body}<br/>{body2}<img src='{photo}' width='{pw}' "
                   "style='margin-top:6px;border-radius:4px'/>",
           "style": {"fontSize": "12px", "maxWidth": "300px"}}
    view = pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom, min_zoom=max(10.0, zoom - 2.5), max_zoom=18.5)
    if basemap.is_offline(st.session_state):
        return pdk.Deck(layers=basemap.offline_layers() + layers, initial_view_state=view,
                        map_provider=None, map_style=None, tooltip=tip, height=height)
    return pdk.Deck(layers=layers, initial_view_state=view, map_provider="carto",
                    map_style=pdk.map_styles.CARTO_LIGHT, tooltip=tip, height=height)


def _bounds(D_all, S) -> list[tuple]:
    return [(i, j) for (i, j) in D_all if i in S and j not in S]


def _boundary_popup(o: dict):
    """지도에서 누른 지점 — 로드뷰 사진과 수치 (경계쌍 · 문제 구간 공용)."""
    st.markdown(f"**{o.get('kind', '')}** · {o['dong']} · 구간 {o['lid']}")
    f = _photo_file(o["lid"])
    if f is not None:
        st.image(_photo_bytes(o['lid']), use_container_width=True)
        if o["lid"] in PHOTO_NOTE:
            st.caption(PHOTO_NOTE[o["lid"]])
    else:
        st.info("현장 사진 미보유 지점. 하단 버튼으로 로드뷰 확인 가능.")
    facts = o.get("facts") or []
    if facts:
        c = st.columns(len(facts))
        for col, (lab, val, note) in zip(c, facts):
            if str(val)[:1].isdigit() or str(val)[:1] in "-+":
                _metric(col, lab, val, note or None)
            else:                                   # 이름 같은 긴 글자 — 잘리지 않게 작게
                col.markdown(f"<div style='font-size:0.85rem;color:#5B6576'>{lab}</div>"
                             f"<div style='font-size:1.15rem;font-weight:600;color:{INK};line-height:1.35'>{val}</div>"
                             + (f"<div class='rp-fig' style='margin:0.2rem 0 0 0'>{note}</div>" if note else ""),
                             unsafe_allow_html=True)
    st.link_button("카카오맵 로드뷰에서 보기",
                   f"https://map.kakao.com/link/roadview/{o['lat']:.6f},{o['lon']:.6f}",
                   use_container_width=True)



try:                                                  # 사진 크기에 맞춘 중간 폭 (구버전은 'medium' 이 없어 작은 폭)
    _boundary_popup = st.dialog("현장 보기", width="medium")(_boundary_popup)
except Exception:
    _boundary_popup = st.dialog("현장 보기")(_boundary_popup)

def _metric(col, label, value, note=None, good=None):
    """보고서용 수치. note 는 설명 문구(화살표 없음), good 은 증감 표시(줄면 초록)."""
    if good is not None:
        col.metric(label, value, good, delta_color="inverse")
        return
    try:
        col.metric(label, value, note, delta_color="off", delta_arrow="off")
    except TypeError:
        col.metric(label, value, note, delta_color="off")


def _tip(info: str | None) -> str:
    """ⓘ — 마우스를 올리면 출처·자료·기준이 뜨는 작은 표시 (그림·표·자료 공용)."""
    if not info:
        return ""
    import html as _h
    return f"<span class='ip' tabindex='0'>ⓘ<span class='ip-box'>{_h.escape(info)}</span></span>"


def _full_install_html(d: dict, height: int = 430) -> None:
    """위험군 전면 설치 — 차트(좌)·단가/예산(우상)·수치(우하)를 한 HTML로. 입력 변화에 즉시 반응."""
    import json as _json
    import streamlit.components.v1 as _cv1
    html_ = """
<style>
*{box-sizing:border-box;font-family:"Source Sans Pro","Source Sans 3",-apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif}
body{margin:0;color:#2B3348}
.w{display:flex;gap:2.2rem}.l{flex:1.6;min-width:0}.r{flex:1;min-width:0;padding-tp:4px}
.lab{font-size:14px;margin:0 0 6px;display:flex;justify-content:space-between;align-items:center}
.q{display:inline-block;width:16px;height:16px;border:1.3px solid #8A93A3;border-radius:50%;font-size:11px;line-height:13px;text-align:center;color:#6B7486;cursor:help;position:relative}
.q:hover .qb{display:block}.qb{display:none;position:absolute;right:0;tp:20px;width:240px;background:#2B3348;color:#fff;font-size:12px;line-height:1.45;padding:7px 9px;border-radius:6px;text-align:left;z-index:5}
.num{display:flex;border:1px solid #E1E5EB;border-radius:8px;background:#F0F2F6;height:40px;overflow:hidden}
.num input{flex:1;border:0;background:transparent;font-size:15px;padding:0 12px;color:#2B3348;outline:none;min-width:0}
.num button{width:38px;border:0;background:transparent;font-size:18px;color:#2B3348;cursor:pointer}.num button:hover{background:#E6E9EF}
.sv{text-align:right;color:#C23B22;font-size:13px;height:16px;position:relative}
input[type=range]{width:100%;accent-color:#C23B22;margin:2px 0 0}
.cap{font-size:13px;color:#8A93A3;margin:8px 0 22px}
.qb2{margin-top:8px;border:1px solid #E1E5EB;background:#fff;border-radius:6px;font-size:12.5px;padding:3px 10px;color:#2B3348;cursor:pointer}.qb2:hover{border-color:#C23B22;color:#C23B22}.qb2.on{border-color:#C23B22;color:#C23B22;background:#FBEDEA}
.m{display:grid;grid-template-columns:1fr 1fr;gap:14px 18px}
.mt{font-size:14px;margin-bottom:2px}.mv{font-size:34px;line-height:1.25;font-weight:400}
.mn{display:inline-block;font-size:13px;background:#F0F2F6;color:#5B6576;border-radius:6px;padding:1px 7px;margin-tp:4px}
.lg{display:flex;gap:16px;font-size:12px;margin:2px 0 4px 40px}.lg i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
svg text{font-size:11px;fill:#5B6576}
</style>
<div class=w><div class=l><div class=lg id=lg></div><svg id=c width=100% height=400></svg></div>
<div class=r>
 <div class=lab>설치 단가 (m당 만 원)<span class=q>?<span class=qb id=uh></span></span></div>
 <div class=num><input id=u type=number min=10 max=1000 step=5><button id=um>−</button><button id=up>+</button></div>
 <div class=lab style="margin-top:26px">예산 (억 원)</div>
 <div class=sv id=bv></div><input id=b type=range>
 <button class=qb2 id=bc></button>
 <div class=cap id=cap></div>
 <div class=m>
  <div><div class=mt>추가 설치 길이</div><div class=mv id=m1></div><span class=mn id=n1></span></div>
  <div><div class=mt>위험군 커버리지</div><div class=mv id=m2></div><span class=mn id=n2></span></div>
  <div style="grid-column:1/3"><div class=mt>연간 전기료 (추정)</div><div class=mv id=m3></div><span class=mn>현행 + 추가 · 1.7 km당 4천만 원</span></div>
 </div></div></div>
<script>
const D=__DATA__;const $=i=>document.getElementById(i);
const f2=v=>v.toLocaleString('ko-KR',{minimumFractionDigits:2,maximumFractionDigits:2});
const f1=v=>v.toLocaleString('ko-KR',{minimumFractionDigits:1,maximumFractionDigits:1});
const C1='#1F6FEB',C2='#B4401F';
$('uh').textContent=D.unit_help;$('u').value=D.unit0;
function interp(x,xs,ys){if(x<=xs[0])return ys[0];for(let i=1;i<xs.length;i++){if(x<=xs[i]){const t=(x-xs[i-1])/((xs[i]-xs[i-1])||1);return ys[i-1]+t*(ys[i]-ys[i-1]);}}return ys[ys.length-1];}
const cov=(b,u)=>100*(D.heat_m+Math.min(b*1e8/(u*1e4),D.un_m))/(D.st_m||1);
const efp=(b,u)=>100*(D.ef_h+interp(b*1e8/(u*1e4),D.cl,D.ce))/(D.ef_all||1);
$('lg').innerHTML=`<span><i style="background:${C1}"></i>위험군 커버리지</span>`+(D.has_ef?`<span><i style="background:${C2}"></i>기대 미끄러짐 방지 (효율 순 설치)</span>`:'');
let tp=1;
function setRange(keep){const u=+$('u').value||D.unit0;const full=D.un_m*u*1e4/1e8;tp=Math.max(1,Math.ceil(full));
 const r=$('b');const old=+r.value;r.min=0;r.max=tp;r.step=0.01;
 r.value=(keep&&old<=tp)?old:tp;$('cap').textContent=`위험군 미설치 ${f2(D.un_m/1000)} km의 전면 설치 소요 예산 ${f2(full)}억`;}
function draw(){const u=+$('u').value||D.unit0,b=+$('b').value;const svg=$('c');const W=svg.clientWidth||700,H=400;
 const L=44,R=48,T=28,B=40,iw=W-L-R,ih=H-T-B;const X=v=>L+v/tp*iw,Y=v=>T+(1-v/100)*ih;let s='';
 for(let g=0;g<=100;g+=20){s+=`<line x1=${L} x2=${L+iw} y1=${Y(g)} y2=${Y(g)} stroke="#EEF1F5"/><text x=${L-8} y=${Y(g)+4} text-anchor=end>${g}</text>`;}
 const stp=[1,2,5,10,20,25,50,100,200].find(v=>tp/v<=10)||500;
 for(let v=0;v<=tp+1e-9;v+=stp){s+=`<text x=${X(v)} y=${T+ih+16} text-anchor=middle>${v}</text>`;}
 s+=`<line x1=${L} x2=${L+iw} y1=${T+ih} y2=${T+ih} stroke="#8A93A3"/>`;
 s+=`<text x=${L+iw/2} y=${H-4} text-anchor=middle>예산 (억 원)</text><text transform="translate(12,${T+ih/2}) rotate(-90)" text-anchor=middle>위험군 대비 (%)</text>`;
 const N=120;const line=(fn,c)=>{let d='';for(let i=0;i<=N;i++){const v=tp*i/N;d+=(i?'L':'M')+X(v).toFixed(1)+','+Y(fn(v,u)).toFixed(1);}return `<path d="${d}" fill=none stroke="${c}" stroke-width="2.2"/>`;};
 s+=line(cov,C1);if(D.has_ef)s+=line(efp,C2);
 s+=`<line x1=${X(b)} x2=${X(b)} y1=${T} y2=${T+ih} stroke="#8A93A3" stroke-dasharray="4 3"/>`;
 const pts=[[cov(b,u),C1]];if(D.has_ef)pts.push([efp(b,u),C2]);
 pts.forEach(([v,c],k)=>{const near=pts.length>1&&Math.abs(pts[0][0]-pts[1][0])<6;const hiK=pts.length>1&&pts[1][0]>=pts[0][0]?1:0;const dy=near?(k===hiK?-10:16):-8;const right=X(b)>L+iw-60;
  s+=`<circle cx=${X(b)} cy=${Y(v)} r=5.5 fill="${c}"/><text x=${X(b)+(right?-8:8)} y=${Y(v)+dy} text-anchor=${right?'end':'start'} style="font-weight:700;fill:#2B3348;font-size:12px">${f1(v)}%</text>`;});
 svg.innerHTML=s;
 const add=Math.min(b*1e8/(u*1e4),D.un_m);
 $('bv').textContent=f2(b);$('bc').textContent='현행 예산 ('+f2(curB(u))+'억)';$('bc').classList.toggle('on',Math.abs(b-curB(u))<0.011);$('m1').textContent=f2(add/1000)+' km';$('n1').textContent=D.cur_m?`현행 열선의 ${f1(add/D.cur_m)}배`:'';
 $('m2').textContent=f1(cov(b,u))+'%';$('n2').textContent='현행 '+f1(cov(0,u))+'%';
 $('m3').textContent=f2((D.cur_m+add)/1700*0.4)+'억';}
const curB=u=>D.cur_b0*u/D.unit0;          // 기본 단가에서 현행 예산과 일치
$('bc').onclick=()=>{const u=+$('u').value||D.unit0;$('b').value=Math.min(tp,curB(u));draw();};
$('b').addEventListener('input',draw);$('u').addEventListener('input',()=>{setRange(true);draw();});
$('um').onclick=()=>{$('u').value=Math.max(10,(+$('u').value||D.unit0)-5);setRange(true);draw();};
$('up').onclick=()=>{$('u').value=Math.min(1000,(+$('u').value||D.unit0)+5);setRange(true);draw();};
window.addEventListener('resize',draw);setRange(false);draw();
</script>"""
    _cv1.html(html_.replace("__DATA__", _json.dumps(d, ensure_ascii=False)), height=height)


def _fig(n, text, info=None):
    st.markdown(f"<div class='rp-fig'><b>그림 {n}.</b> {text} {_tip(info)}</div>", unsafe_allow_html=True)


def _tbl(n, text, info=None):
    st.markdown(f"<div class='rp-fig'><b>표 {n}.</b> {text} {_tip(info)}</div>", unsafe_allow_html=True)


def _footer():
    st.markdown(
        "<div class='rp-src'>자료: 서울특별시 자치구별 도로열선 설치 현황(서울 열린데이터광장) · 서울특별시 10 m 도로구간 추정 "
        "유동인구(B030, 2016.12, 평일 06~11시) · 국토지리정보원 수치지형도 1:1,000 · Dadkhah et al.(2026) WinterLab 빙판 보행 "
        "58세션 · 행정동 경계(2023.7). 결과는 골목길 후보군 내 전략 비교로 해석함.</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# 문제 구간 — 현장(로드뷰) 중심으로 보여 줄 지점 고르기
# ══════════════════════════════════════════════════════════════════════
POI_FILE = APP_ROOT / "data" / "demo_poi.csv"     # OpenStreetMap 편의시설 (발표 대상지 주변)
POI_RADIUS_M = 150
POI_ORDER = ["지하철역", "학교", "시장·마트", "주민센터·도서관", "병원·의원", "어린이·복지"]
PROB_TYPES = {
    "C": "편의시설 인접 고통행 미설치 구간",
    "A": "저통행 설치 구간",
    "B": "하류 위험전이 경계쌍",
}
PROB_COLOR = {"A": [31, 111, 235], "B": list(C_BND), "C": [224, 103, 74]}


@st.cache_data(show_spinner=False)
def _poi() -> pd.DataFrame:
    if not POI_FILE.exists():
        return pd.DataFrame(columns=["name", "category", "lat", "lon"])
    d = pd.read_csv(POI_FILE)
    d["name"] = d["name"].fillna("").replace("", np.nan)
    d.loc[d.name.isna(), "name"] = d.loc[d.name.isna(), "category"].map(
        lambda c: {"지하철역": "지하철역 출입구"}.get(c, c))
    return d[d.category != "약국"].reset_index(drop=True)


def _dist_m(lat, lon, lats, lons):
    kx = 111_320 * math.cos(math.radians(lat))
    return np.hypot((np.asarray(lons) - lon) * kx, (np.asarray(lats) - lat) * 111_320)


def _problem_items(rt: pd.DataFrame, kind: str, n: int = 4) -> list[dict]:
    """유형별 대표 지점 n곳. 사진은 docs/demo_photos/<구간>.jpg 가 있으면 쓴다."""
    gm = rt[rt.road_type == "골목길"].copy()
    out = []

    def item(r, kind_label, facts, extra=""):
        return {"lid": r.link_id, "dong": r.dong or "-", "lat": float(r.lat), "lon": float(r.lon),
                "kind": kind_label, "facts": facts, "extra": extra}

    if kind == "A":
        a = gm[gm.heat & gm.slope_pct.notna() & gm.flow.notna()].sort_values("expected_slips").head(n)
        med = gm.flow.median()
        for r in a.itertuples():
            out.append(item(r, PROB_TYPES["A"],
                            [["평균 유동인구", f"{r.flow:.1f}", f"골목길 중앙값 {med:.1f}"],
                             ["경사도", f"{fv(r.slope_pct, U_PCT)}", ""],
                             ["기대 미끄러짐", f"{fv(r.expected_slips, U_CASE)}", "열선이 막는 양"]]))
    elif kind == "C":
        poi = _poi()
        c = gm[~gm.heat & (gm.risk.fillna(0) >= 0.414) & gm.flow.notna()]
        if len(poi) and len(c):
            best = {}
            for r in c.itertuples():
                dd = _dist_m(r.lat, r.lon, poi.lat, poi.lon)
                i = int(np.argmin(dd))
                if dd[i] > POI_RADIUS_M:
                    continue
                cat = poi.category[i]
                if cat not in best or r.expected_slips > best[cat][0].expected_slips:
                    best[cat] = (r, poi.name[i], float(dd[i]))
            picked = []
            for cat in POI_ORDER:
                if cat in best and len(picked) < n:
                    r, pname, dist = best[cat]
                    if all(_dist_m(r.lat, r.lon, [p.lat], [p.lon])[0] > 60 for p, *_ in picked):
                        picked.append((r, pname, dist, cat))
            for r, pname, dist, cat in picked:
                out.append(item(r, PROB_TYPES["C"],
                                [["가까운 편의시설", pname, (f"{cat} · " if not pname.startswith(cat) else "") + f"{fv(dist, U_M)}"],
                                 ["평균 유동인구", f"{r.flow:.1f}", f"골목길 상위 {fv(max(1.0, 100*(gm.flow > r.flow).mean()), U_PCT0)}"],
                                 ["경사도", f"{fv(r.slope_pct, U_PCT)}", f"낙상 확률 {fv(r.risk, U_PROB)}"]],
                                extra=pname))
    else:
        # 26724: 로드뷰가 터널 안이라 현장을 보여 주기 어려워 제외 — 대표 3곳만
        b = gm[gm.boundary_down & ~gm.link_id.astype(str).isin({"26724"})].sort_values(
            "max_inflow_drop_m", ascending=False).head(min(n, 3))
        for r in b.itertuples():
            out.append(item(r, PROB_TYPES["B"],
                            [["낙차", f"{fv(r.max_inflow_drop_m, U_DROP)}", "상류 열선 구간 → 하류"],
                             ["하류 경사도", "-" if pd.isna(r.slope_pct) else f"{fv(r.slope_pct, U_PCT)}", ""],
                             ["낙상 확률", "-" if pd.isna(r.risk) else f"{fv(r.risk, U_PROB)}", ""]]))
    return out


# ══════════════════════════════════════════════════════════════════════
# 지역 선택 (⓪) — 발표 대상지 외 지역은 서울 링크 자료로 그 자리에서 진단
# ══════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def _base():
    files = R.find_seoul_files([R.PROJECT_ROOT])
    L, E, geom = R.load_seoul(files)
    flows = [str(f["path"]) for f in R.scan_flow_files([R.PROJECT_ROOT])]
    flow = R.load_flow(flows)[0] if flows else None
    polys = R.load_dong_polygons()
    dong = R.assign_dong(L, polys, flow)
    return L, E, geom, polys, flow, dong, R.region_catalog(L, dong, flow)


@st.cache_resource(show_spinner=False)
def _region(gu: str, dongs: tuple, preset: bool) -> dict:
    """지역 그래프와 현행 진단에 쓰는 값. 발표 대상지는 _load()의 그래프·문맥을 그대로 쓴다."""
    if preset:
        G, _, _, ctx, _, _ = _load()
        cur = ctx.current
        return {"G": G, "D_all": ctx.D_all, "n_cand": len(ctx.cand), "av": R.check_availability(G),
                "benefit": cur["benefit"], "boundary": cur["boundary"], "length_m": cur["length_m"]}
    L, E, geom, polys, flow, dong, _ = _base()
    G = R.build_region_graph(R.Region(gu, dongs, False), L, E, dong, flow, flow_links_only=False)
    av = R.check_availability(G)
    D_all = [(i, j) for i, j, _ in R.downhill_pairs(G)]
    hs = set(R.M.installed_links(G, golmok_only=True))
    risk, fl, _ = R.M.risk_flow(G)
    ben = sum(risk.get(n, 0) * (fl.get(n, 0) or 0) for n in hs) if av["level"] >= 2 else None
    return {"G": G, "D_all": D_all, "n_cand": len(R.M.candidates(G)), "av": av, "benefit": ben,
            "boundary": sum(1 for i, j in D_all if i in hs and j not in hs),
            "length_m": sum(G.nodes[n].get("length_m") or 0 for n in hs)}


def _outline(gu: str, dongs: tuple, preset: bool) -> list:
    """지역 경계 링. 동을 골랐으면 동 경계, 구 전체면 구 경계."""
    polys = _base()[3]
    ds = R.PRESET_DONGS if preset else dongs
    g = R.PRESET_GU if preset else gu
    if ds:
        return [r.tolist() for (gg, d), rings in polys.items() if gg == g and d in ds for r in rings]
    gu_polys, _ = basemap._gu_rows()
    return [p["polygon"] for p in gu_polys if p["name"] == g]


def _ring_center(ring) -> tuple[float, float, float]:
    """다각형 링의 면적 중심 (lon, lat, |면적|)."""
    a = np.asarray(ring, float)
    x, y = a[:, 0], a[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = cr.sum() / 2
    if abs(A) < 1e-12:
        return float(x.mean()), float(y.mean()), 0.0
    return float(((x + x1) * cr).sum() / (6 * A)), float(((y + y1) * cr).sum() / (6 * A)), abs(A)


def _outline_labels(gu: str, dongs: tuple, preset: bool) -> list[dict]:
    """지도에 띄울 이름 — 고른 행정동(가장 큰 조각의 중심), 구 전체면 구 이름."""
    polys = _base()[3]
    ds = R.PRESET_DONGS if preset else dongs
    g = R.PRESET_GU if preset else gu
    out = []
    if ds:
        for (gg, d), rings in polys.items():
            if gg == g and d in ds and len(rings):
                lon, lat, _ = max((_ring_center(r) for r in rings), key=lambda t: t[2])
                out.append({"p": [lon, lat], "name": d})
    else:
        for r in _outline(gu, dongs, preset):
            lon, lat, _ = _ring_center(r)
            out.append({"p": [lon, lat], "name": g})
    return out


@st.cache_data(show_spinner=False)
@_disk_cache
def _addition(B_add: float, delta: float) -> dict:
    """발표 대상지 — 현행 열선 유지 + 추가 설치 MILP (결과는 직렬화 가능한 값만)."""
    ctx_ = _load()[3]
    try:
        r = R.solve_addition(ctx_, B_add, delta)
    except Exception:                                   # CBC 실행 불가 등 — 근사해로 대신한다
        r = R.greedy_addition(ctx_, B_add, delta)
    return {"approx": bool(r.get("approx")), "new": sorted(r["new"], key=str), "add_len_m": r["add_len_m"], "add_won": r["add_won"],
            "add_benefit": r["add_benefit"],
            "base": {k: r["base"][k] for k in ("benefit", "boundary", "exposure", "length_m")},
            "total": {k: r["total"][k] for k in ("benefit", "boundary", "exposure", "length_m")}}


# ══════════════════════════════════════════════════════════════════════
# 보고서
# ══════════════════════════════════════════════════════════════════════
st.markdown(CSS, unsafe_allow_html=True)
if not basemap.is_offline(st.session_state):        # 지도 타일이 덮기 전까지 반짝이는 자리 표시
    st.markdown("<style>[data-testid='stDeckGlJsonChart'] {background:linear-gradient(90deg,#EEF1F5 25%,#F7F8FA 37%,"
                "#EEF1F5 63%); background-size:400% 100%; animation:sk 1.3s ease infinite; border-radius:8px;}</style>",
                unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def _warmed() -> set:
    """이 서버에서 이미 계산해 둔 것 — 처음 한 번만 스켈레톤을 보여 준다."""
    return set()


def _skeleton_html(blocks=("t", "m", "m", "m", "map")) -> str:
    h = {"t": "<div class='sk sk-t'></div>", "m": "<div class='sk sk-m'></div>",
         "map": "<div class='sk sk-map'></div>"}
    return ("<div class='sk-wrap'><div class='sk sk-h'></div><div class='sk-row'>"
            + "".join(h[b] for b in blocks if b == "m") + "</div>"
            + "".join(h[b] for b in blocks if b == "map") + "<div class='sk-note'>자료를 불러오는 중…</div></div>")


_warm = _warmed()
_reg0 = st.session_state.get("demo_region", (R.PRESET_GU, R.PRESET_DONGS, True))
_ph0 = st.session_state.get("demo_phase", "⓪ 대상 지역")
_need = [k for k in ("load", f"region:{_reg0}", "seoul" if _ph0.startswith("①") else None) if k and k not in _warm]
_sk = st.empty()
if _need:
    _sk.markdown(_skeleton_html(), unsafe_allow_html=True)
G, geom, polys, ctx, gdf, meta = _load()          # 발표 대상지 4개 동 — ② 최적 배치에 쓴다
if _need:
    _region(*_reg0)
    if "seoul" in _need:
        _seoul_overview()
    _warm.update(_need)
_sk.empty()
cur = ctx.current
OUT4 = _outline(R.PRESET_GU, R.PRESET_DONGS, True)
golmok = [n for n in G.nodes() if G.nodes[n].get("road_type") == "골목길"]

PHASES = ["⓪ 대상 지역", "① 현행 진단", "② 최적 배치"]
REGION_DEFAULT = (R.PRESET_GU, R.PRESET_DONGS, True)
reg = st.session_state.setdefault("demo_region", REGION_DEFAULT)
rgu, rdongs, rpreset = reg
rlabel = ("성북구 " + " · ".join(R.PRESET_DONGS)) if rpreset else (f"{rgu} " + (" · ".join(rdongs) if rdongs else "전체"))

_rdongs = R.PRESET_DONGS if rpreset else rdongs
_rgu = R.PRESET_GU if rpreset else rgu
REGION_BADGES = "".join(f"<span class='dong-badge'>{d}</span>" for d in _rdongs) or "<span class='dong-badge'>구 전체</span>"
st.markdown(f"<div class='rp-kicker'>시연 · 서울 {_rgu} {REGION_BADGES}</div>", unsafe_allow_html=True)
st.markdown("<div class='rp-title'>열선 융설수의 하류 위험전이 효과를 고려한 골목길 도로열선 최적 배치</div>",
            unsafe_allow_html=True)
st.markdown("<div class='rp-sub'>보행자 중심 MILP 모형 — 경사위험과 하류 전이위험을 함께 고려한 배치 전략</div>",
            unsafe_allow_html=True)

st.session_state.setdefault("demo_phase", PHASES[0])
try:
    phase = st.segmented_control("단계", PHASES, required=True, key="demo_phase", label_visibility="collapsed")
except TypeError:   # 구버전 Streamlit
    phase = st.radio("단계", PHASES, horizontal=True, key="demo_phase", label_visibility="collapsed")


def _go(ph):
    st.session_state["demo_phase"] = ph


if st.session_state.get("_last_phase") != phase:          # 단계가 바뀌면 화면 맨 위로
    if st.session_state.get("_last_phase") is not None:
        import streamlit.components.v1 as _cv1
        _cv1.html("<script>const d=window.parent.document;"
                  "function up(){const e=d.querySelector('[data-testid=\"stMain\"]')||d.querySelector('section.main');"
                  "if(e){e.scrollTop=0;} window.parent.scrollTo(0,0);}"
                  "up(); [100,300,700,1200,2000].forEach(t=>setTimeout(up,t));</script>"
                  f"<!-- {phase} {st.session_state.get('_scroll_n', 0)} -->", height=0)   # 내용이 같으면 다시 실행되지 않는다
        st.session_state["_scroll_n"] = st.session_state.get("_scroll_n", 0) + 1
    st.session_state["_last_phase"] = phase


def _sidebar_steps():
    """사이드바 — 단계 이동과 지금 고른 내용 한 줄씩 (색 강조 없이)."""
    rgv = _region(rgu, rdongs, rpreset)
    sc = st.session_state.get("demo_sc", "S1")
    if str(sc).startswith("직접"):
        bsel, dsel = st.session_state.get("demo_B"), st.session_state.get("demo_d")
        opt = " · ".join(x for x in [f"{fv(bsel/1e8, U_EOK)}" if bsel else "", f"δ {dsel:g}" if dsel is not None else ""] if x)
    elif str(sc).startswith("S2"):
        opt = f"S2 · {fv(1.3 * cur['spent_won']/1e8, U_EOK)} · δ 5"
    else:
        opt = f"S1 · {fv(cur['spent_won']/1e8, U_EOK)} · δ 4"
    notes = {PHASES[0]: f"{_rgu} " + REGION_BADGES
                        + ("" if rgv["av"]["level"] >= 2 else " · 자료 추가 필요"),
             PHASES[1]: f"경계쌍 {rgv['boundary']}곳",
             PHASES[2]: opt if rpreset else "발표 대상지에서 가능"}
    with st.sidebar:
        st.caption("시연 단계")
        for i, ph in enumerate(PHASES):
            st.button(("▸ " if phase == ph else "") + ph, key=f"sb_nav_{i}", on_click=_go, args=(ph,),
                      type="tertiary")
            st.markdown(f"<div class='sb-note'>{notes[ph]}</div>", unsafe_allow_html=True)


_sidebar_steps()


# ── ⓪ 대상 지역 ──────────────────────────────────────────────────────
DATA_SOURCES = [
    ("현행 열선", "heat", "서울특별시 자치구별 도로열선 설치 현황 (공공누리 4유형)",
     "서울 열린데이터광장", "https://data.seoul.go.kr/dataList/OA-22584/F/1/datasetView.do"),
    ("경사도", "slope", "수치지형도 1:1,000 등고선·표고점 (국토지리정보원·서울특별시)",
     "국토정보플랫폼", "https://map.ngii.go.kr"),
    ("결빙취약구간", "icing", "행정안전부 상습 결빙구간 (도로명 기준, 링크에 매칭)",
     "공공데이터포털", "https://www.data.go.kr/data/15077003/fileData.do"),
    ("유동인구", "flow", "10 m 도로구간별 추정 유동인구 B030 (빅데이터캠퍼스 반출 승인 필요)",
     "서울시 빅데이터캠퍼스", "https://bigdata.seoul.go.kr"),
]
#: 자료가 없을 때 정보를 요청할 기관
DATA_ORG = {"heat": "서울특별시 도로관리과 (자치구 도로과)",
            "slope": "국토지리정보원 (국토정보플랫폼 공간정보 신청)",
            "icing": "행정안전부 재난안전데이터 (자치구 도로과 결빙취약구간 현황)",
            "flow": "서울특별시 빅데이터캠퍼스 (데이터 반출 신청)"}

@st.cache_data(show_spinner=False)
def _icing_ids() -> set:
    L = _base()[0]
    return set(L.loc[L.icing.fillna(False).astype(bool), "link_id"].astype(str)) if "icing" in L else set()


NEED_WHAT = {
    "heat": "골목길 열선 설치 위치 (도로명·구간 시종점 또는 좌표, 설치 연도)",
    "slope": "1:1,000 수치지형도 등고선·표고점 (도로 링크 양 끝 표고 계산용)",
    "icing": "결빙취약구간 목록 (도로명·구간, 지정 연도) — 참고 자료",
    "flow": "10 m 도로구간별 추정 유동인구 B030 (평일 06~11시, 연령 전체 집계)",
}


@st.dialog("필요한 자료")
def _need_dialog(key: str):
    name, _, desc, site, url = next(d for d in DATA_SOURCES if d[1] == key)
    st.markdown(f"#### {name}")
    st.markdown(f"**필요한 정보**  \n{NEED_WHAT[key]}")
    st.markdown(f"**자료**  \n{desc}")
    st.markdown(f"**요청 기관**  \n{DATA_ORG[key]}")
    st.link_button(f"{site}로 이동 ↗", url, type="primary", use_container_width=True)


def _status(ok: bool, need_msg: str = "") -> str:
    if ok:
        return "<span class='st-ok'>* 데이터 준비 완료</span>"
    return f"<span class='st-need' title='{need_msg}'>* 데이터 추가 필요</span>"


@st.dialog("자료 추가", width="large")
def _add_data_dialog(missing: list[str]):
    """빠진 자료를 받는 곳 안내 · 공유 자료(Google Drive) 받기 · 파일 올리기."""
    from utils.data_bootstrap import DEFAULT_DRIVE_URL, download_from_drive, extract_archive_to, save_uploaded_to
    for name, key, desc, site, url in DATA_SOURCES:
        if key in missing:
            st.markdown(f"**{name}** — {desc}  \n정보 요청: {DATA_ORG[key]} · [{site} ↗]({url})")
    st.divider()
    st.markdown("**팀 공유 자료 받기** · 도로 라인과 링크 자료 묶음(Google Drive)")
    if st.button("Google Drive에서 받기", use_container_width=True):
        with st.spinner("내려받는 중..."):
            tmp = R.DATA / "_drive_bundle.zip"
            download_from_drive(DEFAULT_DRIVE_URL, tmp)
            placed = extract_archive_to(tmp, R.DATA)
            tmp.unlink(missing_ok=True)
        st.success("배치: " + ", ".join(placed))
    st.markdown("**파일 올리기** · 유동인구 B030 CSV 또는 링크 자료 zip/parquet")
    ups = st.file_uploader("파일", type=["csv", "zip", "parquet"], accept_multiple_files=True,
                           label_visibility="collapsed")
    if ups and st.button("올린 파일 적용", type="primary", use_container_width=True):
        for f in ups:
            if f.name.lower().endswith(".csv"):
                save_uploaded_to(f, f.name, R.FLOW_UPLOAD_DIR).rename(R.FLOW_UPLOAD_DIR / f.name)
            else:
                tmp = save_uploaded_to(f, f.name, R.DATA)
                extract_archive_to(tmp, R.DATA)
                tmp.unlink(missing_ok=True)
        _base.clear(); _region.clear()
        st.rerun()


if phase == PHASES[0]:
    cat = _base()[6]
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("**지역**")
        # 시·도
        c = st.columns([2.2, 1.2], vertical_alignment="center")
        c[0].selectbox("시·도", ["서울특별시"], key="demo_sido", label_visibility="collapsed")
        c[1].markdown(_status(True), unsafe_allow_html=True)
        # 자치구
        gus = sorted(cat.gu.unique())
        c = st.columns([2.2, 1.2], vertical_alignment="center")
        gu = c[0].selectbox("자치구", gus, index=gus.index(rgu) if rgu in gus else 0, key="demo_gu",
                            label_visibility="collapsed")
        L0 = _base()[0]
        gm_gu = L0[(L0.gu == gu) & (L0.road_type == "골목길")]
        gu_ok = len(gm_gu) > 0 and gm_gu.slope_pct.notna().mean() >= R.LEVEL_MIN_COVERAGE
        c[1].markdown(_status(gu_ok, "경사·표고 결합 부족"), unsafe_allow_html=True)
        # 행정동
        dl = sorted(d for d in cat.loc[cat.gu == gu, "dong"].unique() if d != "(동 미상)")
        c = st.columns([2.2, 1.2], vertical_alignment="center")
        if dl:
            dflt = [d for d in (R.PRESET_DONGS if rpreset else rdongs) if d in dl] if gu == rgu else []
            ks = {d: f"demo_dongs_{gu}__{d}" for d in dl}
            for d in dl:
                st.session_state.setdefault(ks[d], d in dflt)

            def _all_dongs(v_, ks_=ks):
                for k_ in ks_.values():
                    st.session_state[k_] = v_
            ds = tuple(d for d in dl if st.session_state[ks[d]])
            lab = ("구 전체" if not ds else ", ".join(ds[:3]) + (f" 외 {len(ds) - 3}곳" if len(ds) > 3 else ""))
            with c[0].popover(f"행정동 · {lab}", key=f"demo_dongpop_{gu}", use_container_width=True):
                bc = st.columns(2)
                bc[0].button("모두 선택", key=f"demo_dall_{gu}", on_click=_all_dongs, args=(True,), use_container_width=True)
                bc[1].button("모두 해제", key=f"demo_dnone_{gu}", on_click=_all_dongs, args=(False,), use_container_width=True)
                st.caption("선택 없음 = 구 전체")
                with st.container(height=min(320, 34 * len(dl) + 16), border=False):
                    for d in dl:
                        st.checkbox(d, key=ks[d])
            ds = tuple(d for d in dl if st.session_state[ks[d]])
        else:
            c[0].selectbox("행정동", ["구 전체 (행정동 경계 자료 없음)"], key=f"demo_dongs_{gu}",
                           label_visibility="collapsed", disabled=True)
            ds = ()
        is_preset = gu == R.PRESET_GU and set(ds) == set(R.PRESET_DONGS)
        sel = REGION_DEFAULT if is_preset else (gu, ds, False)
        if sel != reg:                       # 머리말의 지역 이름까지 바로 바뀌도록
            st.session_state["demo_region"] = sel
            st.rerun()
        rg = _region(*sel)
        av = rg["av"]
        have = {"heat": av["heat_links"] > 0,
                "slope": min(av["slope_cov"], av["z_cov"]) >= R.LEVEL_MIN_COVERAGE,
                "flow": av["flow_cov"] >= R.LEVEL_MIN_COVERAGE}
        missing = [k for k, v in have.items() if not v]       # 결빙취약구간은 참고 자료 — 없어도 진행
        _ic = _icing_ids()
        n_ic = sum(1 for n in rg["G"].nodes() if str(rg["G"].nodes[n].get("link_id") or n) in _ic)
        have["icing"] = n_ic > 0
        need_msg = "빠진 자료: " + ", ".join(n for n, k, *_ in DATA_SOURCES if k in missing)
        c[1].markdown(_status(not missing, need_msg), unsafe_allow_html=True)

        st.markdown("**자료**")
        for name, key, desc, site, url in DATA_SOURCES:
            rc = st.columns([1.1, 0.7, 1.6], vertical_alignment="center")
            rc[0].markdown(f"<span class='ds-name'>{name}</span> {_tip(desc + chr(10) + '제공: ' + DATA_ORG[key])}",
                           unsafe_allow_html=True)
            if have[key]:
                rc[1].markdown("<span class='ds-badge ok'>있음</span>", unsafe_allow_html=True)
            elif rc[1].button("필요", key=f"need_{key}", type="tertiary", help="필요 자료 안내"):
                _need_dialog(key)
            rc[2].markdown(f"<a class='ds-link' href='{url}' target='_blank' title='{desc}'>{site} ↗</a>",
                           unsafe_allow_html=True)

        st.markdown("**분석 조건**")
        cc = st.columns([1, 1, 1], vertical_alignment="bottom")
        road_t = cc[0].selectbox("도로 유형", ["골목길 (보행)", "대형도로 (차량)", "전체 도로"], key="demo_road",
                                 help="발표 모형의 후보는 보행 골목길로 한정함. 차량 편익 산정에는 차량 통행 자료가 필요함.")
        time_t = cc[1].selectbox("유동인구 시간대", ["평일 06~11시", "평일 11~17시", "평일 17~22시", "평일 전일"],
                                 key="demo_ftime", help="출근·등교 시간대로, 결빙 해소 이전 보행이 집중되는 시간대임.")
        age_t = cc[2].selectbox("연령대", ["전체", "20대 이하", "30~50대", "60대 이상"], key="demo_fage")
        cond_msgs = []
        if not road_t.startswith("골목길"):
            cond_msgs.append("차량 통행 자료(교통량·도로 등급) 필요")
        if not time_t.startswith("평일 06~11") or age_t != "전체":
            cond_msgs.append("보유 유동인구 자료는 평일 06~11시·연령 전체 집계본이며, 그 외 조건은 B030 원자료가 필요함")
        st.markdown(_status(not cond_msgs, " / ".join(cond_msgs)), unsafe_allow_html=True)
        if cond_msgs and "flow" not in missing:
            missing = missing + ["flow"]

        if not missing:
            st.button("현행 진단으로 →", type="primary", on_click=_go, args=(PHASES[1],), use_container_width=True)
        else:
            b = st.columns(2)
            if b[0].button("자료 추가", type="primary", use_container_width=True):
                _add_data_dialog(missing)
            if av["level"] >= 1:
                b[1].button("현행 진단만 보기", on_click=_go, args=(PHASES[1],), use_container_width=True,
                            help="경사·열선 자료 기반 진단은 가능하며, 최적 배치에는 유동인구 자료가 필요함.")

    with right:
        out = _outline(*sel)
        gu_polys, _ = basemap._gu_rows()
        lay = [pdk.Layer("PolygonLayer", gu_polys, id="r-gu", get_polygon="polygon", filled=False, stroked=True,
                         get_line_color=[120, 130, 150, 230], line_width_min_pixels=1.2),
               pdk.Layer("PolygonLayer", [{"polygon": r} for r in out], id="r-sel", get_polygon="polygon",
                         filled=True, stroked=True, get_fill_color=[224, 103, 74, 90],
                         get_line_color=[194, 59, 34, 255], line_width_min_pixels=2),
               pdk.Layer("TextLayer", _outline_labels(*sel), id="r-name", get_position="p", get_text="name",
                         get_size=14, size_units='"pixels"', get_color=[110, 30, 15, 255], font_weight=700,
                         character_set='"auto"', font_family='"Apple SD Gothic Neo, Noto Sans KR, sans-serif"',
                         font_settings={"sdf": True}, outline_width=3, outline_color=[255, 255, 255, 230])]
        pts = np.array([p for r in out for p in r]) if out else np.array([[126.9869, 37.5636]])
        lo0, la0 = pts.min(0); lo1, la1 = pts.max(0)
        # 지도 영역(세로가 조금 긴 직사각형)에 경계 전체가 여백을 두고 들어오도록
        span = max((la1 - la0) * 0.85, (lo1 - lo0) * math.cos(math.radians((la0 + la1) / 2)), 0.004)
        view = pdk.ViewState(latitude=float((la0 + la1) / 2), longitude=float((lo0 + lo1) / 2),
                             zoom=float(np.clip(7.5 + math.log2(1 / span), 9.0, 15)), min_zoom=9.0, max_zoom=17)
        if basemap.is_offline(st.session_state):
            st.pydeck_chart(pdk.Deck(layers=basemap.offline_layers() + lay, initial_view_state=view,
                                     map_provider=None, map_style=None, height=620), use_container_width=True, height=620)
        else:
            st.pydeck_chart(pdk.Deck(layers=lay, initial_view_state=view, map_provider="carto",
                                     map_style=pdk.map_styles.CARTO_LIGHT, height=620), use_container_width=True, height=620)
    st.stop()

# ── ① 현행 진단 (선택한 지역) ─────────────────────────────────────────
if phase == PHASES[1]:
    rg = _region(rgu, rdongs, rpreset)
    Gr, av = rg["G"], rg["av"]
    has_flow = av["level"] >= 2
    golmok_r = [n for n in Gr.nodes() if Gr.nodes[n].get("road_type") == "골목길"]
    heat_r = [n for n in Gr.nodes() if Gr.nodes[n].get("heating_installed_precise")]
    cur_links_r = set(R.M.installed_links(Gr, golmok_only=True))
    rt = R.risk_table(Gr)
    gm = rt[rt.road_type == "골목길"]
    steep = gm[gm.steep]
    out_r = _outline(rgu, rdongs, rpreset)
    geom_r = _base()[2] if not rpreset else geom

    srcs = ["열선 2026.5", "수치지형도 1:1,000", "유동인구 B030 · 평일 06~11시" if has_flow else "유동인구 없음",
            "낙상 확률 WinterLab"]
    st.markdown(f"<div class='rp-src-line'>서울 {_rgu} {REGION_BADGES}<span class='sep'>|</span>"
                + " · ".join(srcs) + "</div>", unsafe_allow_html=True)
    # ── 1. 현행 열선 실태 (선택 지역 기준) ───────────────────────────────
    st.header("1. 현행 열선 실태", help="열선: 서울 열린데이터광장 자치구별 도로열선 설치현황(2026.5), VWorld 지오코딩 후 도로링크 매칭  \n경계쌍: 인접 골목길 중 고도차 2 m 이상·상류에만 열선 설치  \n위험군: 경사도 5.56% 이상")
    sv = _seoul_overview()
    hs_ = set(cur_links_r)
    gol_ = {n for n in Gr.nodes() if Gr.nodes[n].get("road_type") == "골목길"}
    pairs_ = [(i, j) for i, j in rg["D_all"] if i in gol_]          # 현행 경계쌍 수와 같은 기준
    pop_ = [(i, j) for i, j in pairs_ if i in hs_]
    bnd_ = [(i, j) for i, j in pop_ if j not in hs_]
    down_ = {j for _, j in bnd_}
    sl_ = lambda n: Gr.nodes[n].get("slope_pct")  # noqa: E731
    dvals = [sl_(n) for n in down_ if sl_(n) is not None]
    ovals = [sl_(n) for n in gol_ - down_ if sl_(n) is not None]
    rate_ = len(bnd_) / max(len(pop_), 1)
    km_steep = steep.length_m.sum() / 1000
    cov_ = steep[steep.heat].length_m.sum() / max(steep.length_m.sum(), 1)
    gu_polys, _ = basemap._gu_rows()
    seoul_layers = [
        pdk.Layer("PolygonLayer", gu_polys, id="sv-gu", get_polygon="polygon", filled=False, stroked=True,
                  get_line_color=[120, 130, 150, 230], line_width_min_pixels=1.3),
        pdk.Layer("PolygonLayer", [{"polygon": r} for r in out_r], id="sv-tgt", get_polygon="polygon",
                  filled=True, stroked=True, get_fill_color=[224, 103, 74, 70], get_line_color=[194, 59, 34, 255],
                  line_width_min_pixels=2),
        _path_layer(sv["heat"], "sv-heat"),
        pdk.Layer("ScatterplotLayer", sv["pts"], id="sv-bnd", get_position="p", get_radius=2,
                  radius_units='"pixels"', radius_max_pixels=2.5, get_fill_color=C_BND + [190],
                  stroked=False, pickable=True),
    ]
    sview = pdk.ViewState(latitude=37.5636, longitude=126.9869, zoom=9.55, min_zoom=8.8, max_zoom=16)
    MAP_H = 500
    mc1, mc2 = st.columns(2, gap="medium")              # 그림 1·2 한 줄
    tip = {"html": "<b>{title}</b><br/>{body}", "style": {"fontSize": "12px"}}
    if basemap.is_offline(st.session_state):
        sdeck = pdk.Deck(layers=basemap.offline_layers(labels=False) + seoul_layers, initial_view_state=sview,
                         map_provider=None, map_style=None, tooltip=tip, height=MAP_H)
    else:
        sdeck = pdk.Deck(layers=seoul_layers, initial_view_state=sview, map_provider="carto",
                         map_style=pdk.map_styles.CARTO_LIGHT, tooltip=tip, height=MAP_H)
    with mc1:
        st.pydeck_chart(sdeck, use_container_width=True, height=MAP_H)
        _fig(1, f"서울 전역 · 경계쌍 하류 {sv['n_down']:,}곳(경계쌍 {sv['n_bnd']:,}쌍)",
             info="파란 선: 현행 열선 · 남색 점: 경계쌍 하류 · 주황 영역: 대상 지역\n"
                  "도로링크: 서울시 TBGIS 180,460개 · 도로유형: OpenStreetMap 매칭\n"
                  "열선: 서울 열린데이터광장(2026.5) · 경사: 1:1,000 수치지형도")

    risk_of = dict(zip(rt.link_id, rt.risk))
    _rk = lambda n: risk_of.get(str(Gr.nodes[n].get("link_id") or n))  # noqa: E731
    layers = [
        _path_layer(_paths(Gr, geom_r, golmok_r, lambda n: _ramp(_rk(n)), 2.5), "risk"),
        _path_layer(_dash_rows(_paths(Gr, geom_r, heat_r, C_HEAT, 5, "현행 열선")), "heat"),
        *_boundary_layers(Gr, _bounds(rg["D_all"], cur_links_r), "cur"),
    ]
    _ic = _icing_ids()
    ic_rows = [{"p": [float(Gr.nodes[n]["lon"]), float(Gr.nodes[n]["lat"])], "title": "결빙취약구간",
                "body": f"{Gr.nodes[n].get('dong') or ''} · 열선 {'있음' if n in heat_r else '없음'}"}
               for n in Gr.nodes() if str(Gr.nodes[n].get("link_id") or n) in _ic and Gr.nodes[n].get("lon") is not None]
    if ic_rows:
        layers.insert(2, pdk.Layer("ScatterplotLayer", ic_rows, id="icing", get_position="p", get_radius=7,
                                   radius_units='"pixels"', filled=False, stroked=True,
                                   get_line_color=[0, 150, 170, 230], line_width_min_pixels=2, pickable=True))
    with mc2:
        try:
            ev = st.pydeck_chart(_deck(Gr, out_r, layers, MAP_H, zoom_off=-1.0), use_container_width=True, height=MAP_H,
                                 on_select="rerun", selection_mode="single-object", key="cur_map")
        except TypeError:   # 구버전 Streamlit — 클릭 선택 없음
            ev = None
            st.pydeck_chart(_deck(Gr, out_r, layers, MAP_H, zoom_off=-1.0), use_container_width=True, height=MAP_H)
        _fig(2, f"{rlabel} · 골목길 낙상 확률과 현행 열선",
             info="골목길 색: 낙상 확률(어두울수록 높음) · 파란 점선: 현행 열선\n"
                  "청록 고리: 결빙취약구간 · 남색 원: 경계쌍 하류, 삼각형 = 흐름 방향\n"
                  + ("남색 원: 마우스 오버 시 현장 사진, 클릭 시 사진·수치 상세 표시\n" if rpreset
                     else "남색 원: 클릭 시 수치·로드뷰 바로가기 표시\n")
                  + "낙상 확률: WinterLab MAA 경험분포 P(MAA < 경사도)\n"
                  "결빙취약구간: 행정안전부 상습 결빙구간(2025.11), 반경 50 m 이내 링크에 매칭 · 사진: 카카오맵 로드뷰 캡처")

        sel = ev.selection.get("objects", {}).get("cur-p", []) if ev is not None and hasattr(ev, "selection") else []
        if sel:
            o = sel[0]
            if st.session_state.get("_shown_bnd") != o["lid"]:    # 같은 원을 다시 그릴 때마다 열리지 않게
                st.session_state["_shown_bnd"] = o["lid"]
                _boundary_popup(o)
        else:
            st.session_state.pop("_shown_bnd", None)

    k = st.columns(4)
    _metric(k[0], "하류 방치 비율 (대상지)", f"{fv(100*rate_, U_PCT)}",
            f"상류 설치 {len(pop_)}쌍 중 {len(bnd_)}쌍 · 서울 전역 {fv(100*sv['n_bnd']/max(sv['n_pop'],1), U_PCT)}")
    _metric(k[1], "위험군 골목길", f"{fv(km_steep, U_KM)}",
            f"경사 5.56% 이상 · 골목길의 {fv(100*steep.length_m.sum()/max(gm.length_m.sum(),1), U_PCT0)}")
    _metric(k[2], "위험군 열선 커버리지", f"{fv(100*cov_, U_PCT)}", f"현행 열선 {len(cur_links_r)}구간")
    _metric(k[3], "현행 경사위험 방지", "-" if rg["benefit"] is None else f"{fv(rg['benefit'], U_CASE)}",
            "낙상 확률 × 평균 유동인구" if has_flow else "유동인구 자료 필요")
    if dvals and ovals:
        # 분포 — 1:1 평균 비교 대신 경계 하류와 일반 골목길의 경사도·낙상 확률 분포(구간 비율)
        def _dist(vals_d, vals_o, edges, lab, fmt):
            rows_d = []
            for nm_, vv in (("경계 하류", vals_d), ("일반 골목길", vals_o)):
                h_, _ = np.histogram(np.clip(vv, edges[0], edges[-1] - 1e-9), bins=edges)
                for x0, x1, c_ in zip(edges[:-1], edges[1:], h_):
                    rows_d.append({"구분": nm_, "x0": x0, "x1": x1, "비율": 100 * c_ / max(len(vv), 1)})
            dd_ = pd.DataFrame(rows_d)
            means = pd.DataFrame({"구분": ["경계 하류", "일반 골목길"], "평균": [np.mean(vals_d), np.mean(vals_o)]})
            means["t"] = means.apply(lambda r: f"평균 {r['평균']:{fmt}}", axis=1)
            col_ = alt.Color("구분:N", scale=alt.Scale(domain=["경계 하류", "일반 골목길"], range=[COL_RISK, "#C9CFD8"]),
                             legend=alt.Legend(orient="top", title=None))
            enc_h = dict(x=alt.X("x0:Q", title=lab, scale=alt.Scale(domain=[edges[0], edges[-1]])), x2="x1:Q",
                         y=alt.Y("비율:Q", title="구간 비율 (%)", stack=None), y2=alt.datum(0), color=col_,
                         tooltip=["구분", alt.Tooltip("x0:Q", title="부터", format=fmt),
                                  alt.Tooltip("x1:Q", title="까지", format=fmt), alt.Tooltip("비율:Q", format=".1f")])
            bars = (alt.Chart(dd_[dd_["구분"] == "일반 골목길"]).mark_bar(opacity=0.9, binSpacing=1).encode(**enc_h)
                    + alt.Chart(dd_[dd_["구분"] == "경계 하류"]).mark_bar(opacity=0.8, binSpacing=1).encode(**enc_h))
            rules = alt.Chart(means).mark_rule(strokeWidth=2, strokeDash=[5, 3]).encode(x="평균:Q", color=col_)
            txt_ = alt.Chart(means).mark_text(align="left", dx=4, dy=-4, fontSize=11, fontWeight="bold").encode(
                x="평균:Q", y=alt.value(12), text="t:N", color=col_)
            return (bars + rules + txt_).properties(height=230)
        dr = [obs_risk(v) for v in dvals]
        orr = [obs_risk(v) for v in ovals]
        hc = st.columns(2, gap="large")
        hc[0].markdown(f"<div class='tr-mul' style='text-align:left'>경사도 — 경계 하류 평균이 "
                       f"<b style='display:inline;font-size:1.2rem'>{fv(np.mean(dvals)/max(np.mean(ovals),1e-9), U_X2)}</b></div>",
                       unsafe_allow_html=True)
        hc[0].altair_chart(_dist(dvals, ovals, list(range(0, 32, 2)), "경사도 (%)", ".1f"), use_container_width=True)
        hc[1].markdown(f"<div class='tr-mul' style='text-align:left'>낙상 확률 — 경계 하류 평균이 "
                       f"<b style='display:inline;font-size:1.2rem'>{fv(np.mean(dr)/max(np.mean(orr),1e-9), U_X2)}</b></div>",
                       unsafe_allow_html=True)
        hc[1].altair_chart(_dist(dr, orr, [round(x, 1) for x in np.arange(0, 1.01, 0.1)], "낙상 확률", ".2f"),
                           use_container_width=True)
        _fig(3, f"{rlabel} · 경계 하류 {len(down_)}곳과 일반 골목길 {len(gol_ - down_):,}곳의 분포 (막대 = 각 집단 안 비율, 점선 = 평균)",
             info="경계쌍: 인접 골목길 중 중점 고도차 2 m 이상이며 상류에만 열선이 설치된 쌍\n"
                  "하류 방치 비율: 상류 열선 설치 쌍 중 하류 미설치 쌍의 비율\n"
                  "위험군: 경사도 5.56% 이상\n열선: 서울 열린데이터광장 도로열선 설치현황(2026.5), 도로링크 매칭")
    else:
        st.caption("경계쌍 부재로 비교 생략.")

    # ── 2. 골목길 경사 현황 ─────────────────────────────────────────
    st.header("2. 골목길 경사 현황", help="경사도: 1:1,000 수치지형도(국토지리정보원·서울특별시) 등고선·표고점 → 도로링크 양 끝 표고 차 ÷ 거리  \n낙상 확률: Dadkhah 외(2026) WinterLab 빙판 경사 보행 실험 MAA 경험분포  \n위험군: 경사도 5.56% 이상(낙상 확률 0.414 이상)")
    cls_lab = ["5.56% 미만", "5.56~10%", "10~15%", "15~21.3%", "21.3% 이상"]
    g2 = gm.dropna(subset=["slope_pct"]).copy()
    g2["구간"] = pd.cut(g2.slope_pct, [-1e9, 5.56, 10, 15, 21.3, 1e9], labels=cls_lab, right=False).astype(str)
    agg = (g2.groupby(["구간", "heat"]).length_m.sum() / 1000).rename("km").reset_index()
    agg["열선"] = np.where(agg.heat, "설치", "미설치")
    tot = agg.groupby("구간").km.sum()
    cov = (agg[agg.heat].set_index("구간").km / tot).reindex(cls_lab).fillna(0)
    lab = pd.DataFrame({"구간": cls_lab, "km": tot.reindex(cls_lab).fillna(0).values,
                        "txt": [f"{fv(tot.get(c, 0), U_KM)} · 열선 {fv(100*cov[c], U_PCT0)}" for c in cls_lab]})
    H2 = 270
    leg = dict(orient="top", title=None, direction="horizontal")
    ch = alt.Chart(agg).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("구간:N", sort=cls_lab, title=None, scale=alt.Scale(paddingInner=0.3, paddingOuter=0.15)),
        x=alt.X("km:Q", title="골목길 연장 (km)", stack="zero", scale=alt.Scale(domainMax=float(tot.max()) * 1.55)),
        color=alt.Color("열선:N", scale=alt.Scale(domain=["미설치", "설치"], range=["#D5DAE1", "#1F6FEB"]),
                        legend=alt.Legend(**leg)),
        order=alt.Order("열선:N", sort="descending"),
        tooltip=[alt.Tooltip("구간:N", title="경사 구간"), alt.Tooltip("열선:N", title="열선"), alt.Tooltip("km:Q", title="연장 (km)", format=".2f")])
    txt = alt.Chart(lab).mark_text(align="left", dx=5, fontSize=11, color=INK).encode(
        y=alt.Y("구간:N", sort=cls_lab, scale=alt.Scale(paddingInner=0.3, paddingOuter=0.15)), x="km:Q", text="txt:N")
    # 경사별 낙상(미끄러질) 확률 — WinterLab MAA 경험분포
    xs = np.round(np.arange(0, 30.01, 0.25), 2)
    rc = pd.DataFrame({"경사": xs, "확률": [obs_risk(v) for v in xs]})
    marks = pd.DataFrame({"경사": [5.56, 10, 15, 21.3], "확률": [obs_risk(v) for v in (5.56, 10, 15, 21.3)]})
    marks["txt"] = [f"{a:g}% → {b:.2f}" for a, b in zip(marks["경사"], marks["확률"])]
    rk_ch = (alt.Chart(rc).mark_line(interpolate="step-after", color="#B4401F", strokeWidth=2.2).encode(
                 x=alt.X("경사:Q", title="경사도 (%)", scale=alt.Scale(domain=[0, 30])),
                 y=alt.Y("확률:Q", title="낙상(미끄러짐) 확률", scale=alt.Scale(domain=[0, 1.05])),
                 tooltip=[alt.Tooltip("경사:Q", title="경사도 (%)", format=".2f"), alt.Tooltip("확률:Q", title="낙상 확률", format=d3(U_PROB))])
             + alt.Chart(marks).mark_point(filled=True, size=55, color="#B4401F").encode(x="경사:Q", y="확률:Q")
             + alt.Chart(marks).mark_text(align="left", dx=6, dy=10, fontSize=11, color=INK).encode(
                 x="경사:Q", y="확률:Q", text="txt:N")
             + alt.Chart(pd.DataFrame({"경사": [5.56]})).mark_rule(strokeDash=[4, 3], color="#8A93A3").encode(x="경사:Q")
             ).properties(title="경사별 낙상 확률")
    c2 = st.columns(3, gap="medium")
    c2[0].altair_chart((ch + txt).properties(height=H2, title="경사 구간별 골목길 연장"), use_container_width=True)
    c2[1].altair_chart(rk_ch.properties(height=H2 + 21), use_container_width=True)
    if gm.dong.nunique() >= 2:
        dd_ = gm.assign(위험군=np.where(gm.steep, "위험군", "일반")).groupby(["dong", "위험군"]).length_m.sum().div(1000)
        dd_ = dd_.rename("km").reset_index()
        order_d = list(dd_[dd_.위험군 == "위험군"].sort_values("km", ascending=False).dong)
        c2[2].altair_chart((alt.Chart(dd_).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("dong:N", sort=order_d, title=None, scale=alt.Scale(paddingInner=0.3, paddingOuter=0.15)),
            x=alt.X("km:Q", title="골목길 연장 (km)", stack="zero"),
            color=alt.Color("위험군:N", scale=alt.Scale(domain=["위험군", "일반"], range=["#B4401F", "#D5DAE1"]),
                            legend=alt.Legend(**leg)),
            tooltip=[alt.Tooltip("dong:N", title="위치"), alt.Tooltip("위험군:N", title="구분"), alt.Tooltip("km:Q", title="연장 (km)", format=".2f")])
            ).properties(height=H2, title="행정동별 위험군 골목길"),
            use_container_width=True)
        right_txt = "우측: 행정동별 위험군(경사 5.56% 이상) 골목길 연장"
    else:
        c2[2].altair_chart(alt.Chart(g2).mark_bar(color="#B4401F").encode(
            y=alt.Y("slope_pct:Q", bin=alt.Bin(step=2.5), title="경사도 (%)"),
            x=alt.X("sum(length_m):Q", title="연장 (m)")).properties(height=H2 + 21), use_container_width=True)
        right_txt = "우측: 경사별 골목길 연장 분포"
    _fig(4, "좌측: 경사 구간별 골목길 연장과 열선 설치 비율 · 가운데: 경사별 낙상 확률(점선 = 위험군 기준 5.56%) · " + right_txt,
         info="경사도: 국토지리정보원·서울특별시 1:1,000 수치지형도에서 도로링크 양 끝 표고 차 ÷ 거리\n"
              "낙상 확률: Dadkhah 외(2026) WinterLab 빙판 경사 보행 실험 58세션의 최대 안전 경사(MAA) 경험분포 "
              "P(MAA < 경사도)\n위험군: 경사도 5.56% 이상(확률 0.414 이상)\n열선: 서울 열린데이터광장 도로열선 설치현황(2026.5)")

    # ── 3. 문제 구간 — 현장에서 보기 ────────────────────────────────────
    st.header("3. 문제 구간 현장 확인", help="편의시설: OpenStreetMap(약국 제외) · 유동인구: 서울시 B030(평일 06~11시, 연령 전체) · 사진: 카카오맵 로드뷰")
    try:
        ptype = st.segmented_control("유형", list(PROB_TYPES.values()), default=PROB_TYPES["C"],
                                     required=True, key="demo_ptype", label_visibility="collapsed")
    except TypeError:
        ptype = st.radio("유형", list(PROB_TYPES.values()), horizontal=True, key="demo_ptype",
                         label_visibility="collapsed")
    pkey = next(k for k, v in PROB_TYPES.items() if v == ptype)
    items = _problem_items(rt, pkey)
    if not items:
        st.info("해당 유형 구간 없음."
                + (" 편의시설 위치 자료는 발표 대상지 주변에 한함." if pkey == "C" and not rpreset else ""))
    else:
        rows_p = []
        for k_, it in enumerate(items, 1):
            th = _thumb(it["lid"])
            rows_p.append(dict(it, p=[it["lon"], it["lat"]], no=str(k_),
                               title=f"{k_}. {it['dong']} · " + " · ".join((b if a == "가까운 편의시설" else f"{a} {b}") for a, b, _ in it["facts"][:2]),
                               body=it["facts"][-1][0] + " " + it["facts"][-1][1],
                               photo=th or _BLANK, pw=260 if th else 0))
        col_ = PROB_COLOR[pkey]
        play = [
            _path_layer(_paths(Gr, geom_r, golmok_r, C_BG, 1.4), "p-bg"),
            _path_layer(_dash_rows(_paths(Gr, geom_r, heat_r, C_HEAT, 4, "현행 열선")), "p-heat"),
        ]
        if pkey == "C" and len(_poi()):
            pp = _poi()
            play.append(pdk.Layer("ScatterplotLayer",
                                  [{"p": [float(a), float(b)], "title": n_, "body": c_}
                                   for a, b, n_, c_ in zip(pp.lon, pp.lat, pp.name, pp.category)],
                                  id="p-poi", get_position="p", get_radius=4, radius_units='"pixels"',
                                  get_fill_color=[110, 120, 136, 170], pickable=True))
        play += [
            pdk.Layer("ScatterplotLayer", rows_p, id="prob-p", get_position="p", get_radius=13,
                      radius_units='"pixels"', get_fill_color=col_ + [235], stroked=True,
                      get_line_color=[255, 255, 255], line_width_min_pixels=2.5, pickable=True),
            pdk.Layer("TextLayer", rows_p, id="prob-t", get_position="p", get_text="no", get_size=13,
                      size_units='"pixels"', get_color=[255, 255, 255], font_weight=700, pickable=False),
        ]
        cm = st.columns([1.7, 1], gap="medium")
        with cm[0]:
            try:
                ev2 = st.pydeck_chart(_deck(Gr, out_r, play, 600), use_container_width=True, height=600,
                                      on_select="rerun", selection_mode="single-object", key=f"prob_map_{pkey}")
            except TypeError:
                ev2 = None
                st.pydeck_chart(_deck(Gr, out_r, play, 600), use_container_width=True, height=600)
        with cm[1]:
            with st.container(height=600, border=False):
                for k_, it in enumerate(items):
                    with st.container(key=f"pcard_{pkey}_{k_}"):
                        f = _photo_file(it["lid"])
                        if f is not None:
                            st.image(_photo_bytes(it['lid']), use_container_width=True)
                        a0, b0, n0 = it["facts"][0]
                        rest = " · ".join(f"{a} {b}" for a, b, _ in it["facts"][1:])
                        st.markdown(f"<div class='rp-fig' style='margin:0.1rem 0 0.9rem 0'><b>{k_+1}. {it['dong']}</b> · "
                                    f"{'' if a0 == '가까운 편의시설' else a0 + ' '}{b0}{(' (' + n0 + ')') if n0 else ''}<br/>{rest}</div>",
                                    unsafe_allow_html=True)
                        if st.button("자세히", key=f"pbtn_{pkey}_{k_}"):
                            _boundary_popup(it)
        sel2 = ev2.selection.get("objects", {}).get("prob-p", []) if ev2 is not None and hasattr(ev2, "selection") else []
        if sel2:
            o2 = sel2[0]
            if st.session_state.get("_shown_prob") != (pkey, o2["lid"]):
                st.session_state["_shown_prob"] = (pkey, o2["lid"])
                _boundary_popup(o2)
        else:
            st.session_state.pop("_shown_prob", None)
        _fig(5, "번호 원: 유형별 대표 구간(클릭 시 상세) · 파란 점선: 현행 열선" + (" · 회색 점: 편의시설" if pkey == "C" else ""),
             info="편의시설: OpenStreetMap(© OpenStreetMap contributors), 약국 제외\n"
                  "편의시설 인접 고통행 미설치: 반경 150 m 이내 위험군·열선 미설치 골목 중 기대 미끄러짐 최대 구간\n"
                  "저통행 설치: 현행 열선 구간 중 기대 미끄러짐(낙상 확률 × 평균 유동인구) 최소 구간\n"
                  "유동인구: 서울시 B030 10 m 도로구간 추정, 평일 06~11시·연령 전체\n사진: 카카오맵 로드뷰 캡처")

    # ── 4. 전면 설치 시 규모 ────────────────────────────────────────
    st.header("4. 위험군 골목길 전면 설치 시", help="단가 기본값 m당 88만 원(1.7 km 15억, 은평시민신문 2023) · 전기료 1.7 km당 연 4천만 원")
    un = steep[~steep.heat]
    un_m = float(un.length_m.sum())
    cur_m = float(rg["length_m"]) or 1.0
    st_m = float(steep.length_m.sum()) or 1.0
    cov0 = float(steep[steep.heat].length_m.sum()) / st_m
    # 4절은 브라우저 안에서만 계산·렌더 — 단가·예산을 바꿔도 서버 왕복 없이 즉시 반응
    heat_m = float(steep[steep.heat].length_m.sum())
    has_ef = bool(un.flow.notna().any())
    cl_, ce_, ef_all, ef_h = [], [], 1.0, 0.0
    if has_ef:
        u2 = un.assign(ef=un.risk.fillna(0) * un.flow.fillna(0))
        u2 = u2.assign(eff=u2.ef / u2.length_m.clip(lower=1)).sort_values("eff", ascending=False)
        cl = np.r_[0, u2.length_m.cumsum().to_numpy()]; ce = np.r_[0, u2.ef.cumsum().to_numpy()]
        if len(cl) > 400:                                # 곡선 모양만 필요 — 점 수를 줄인다
            idx = np.unique(np.r_[np.linspace(0, len(cl) - 1, 400).astype(int), len(cl) - 1])
            cl, ce = cl[idx], ce[idx]
        cl_, ce_ = [round(float(v), 1) for v in cl], [round(float(v), 3) for v in ce]
        ef_all = float((steep.risk.fillna(0) * steep.flow.fillna(0)).sum()) or 1.0
        ef_h = float((steep[steep.heat].risk.fillna(0) * steep[steep.heat].flow.fillna(0)).sum())
    _full_install_html(dict(un_m=un_m, heat_m=heat_m, st_m=st_m, cur_m=float(rg["length_m"] or 0),
                            cur_b0=float(rg["length_m"] or 0) * R.M.COST_PER_M / 1e8,   # 현행 예산(기본 단가)
                            unit0=int(round(R.M.COST_PER_M / 1e4)), has_ef=has_ef, cl=cl_, ce=ce_,
                            ef_all=ef_all, ef_h=ef_h,
                            unit_help=f"기본값 {fv(R.M.COST_PER_M/1e4, U_MANWON)}(1.7 km 15억). 최근 사업 단가 m당 약 "
                                      f"{fv(UNIT_HIGH_WON/1e4, U_MANWON)}(1.3 km 16억)"))
    _tbl(1, "예산은 위험군 미설치 구간 길이에 단가를 곱해 환산 · 기대 미끄러짐 방지는 (확률 × 유동인구) ÷ 길이가 큰 순으로 설치",
         info="단가 기본값: 발표자료·은평시민신문(2023) 1.7 km 15억 원(3 m 1개 차로)\n"
              "참고: 용산구 2026년 사업 1.3 km 16억 원(서울신문)\n전기료: 1.7 km당 연 4천만 원(은평시민신문 2023)")
    st.markdown("")
    nb = st.columns([1.15, 1])                        # ⓪의 '현행 진단으로' 버튼과 같은 폭·왼쪽 정렬
    nb[0].button("최적 배치로 →", type="primary", on_click=_go, args=(PHASES[2],), use_container_width=True,
                 key="next_to_opt")
    st.stop()

# ── ② 최적 배치 — 유동인구가 있는 발표 대상지만 ─────────────────────────
if not rpreset:
    st.warning(f"**{rlabel}** 지역은 유동인구 자료(B030) 미보유. 최적 배치·전략별 비교·민감도 분석은 "
               "유동인구가 결합된 발표 대상지(성북구 정릉2동·정릉3동·성북동·돈암2동)에 한해 제공함.")
    def _to_preset():
        st.session_state["demo_region"] = REGION_DEFAULT
        st.session_state["demo_gu"] = R.PRESET_GU
        for k_ in [k_ for k_ in st.session_state if str(k_).startswith(f"demo_dongs_{R.PRESET_GU}__")]:
            st.session_state[k_] = k_.split("__", 1)[1] in R.PRESET_DONGS
    st.button("발표 대상지로 보기", type="primary", on_click=_to_preset)
    st.stop()

if gdf is None:
    st.warning("미리 계산한 전수 탐색 결과(data/sensitivity_grid.parquet)부재로 해당 절 표시 불가.")
    st.stop()

# ── 2. 최적 배치 ─────────────────────────────────────────────────────
# ── 권역 — 선정 구간을 위치 기준 k개로 묶어 원으로 표시 (추가 설치 · 재배치 공용) ──────────────
CL_COL = [[46, 58, 89], [46, 125, 107], [122, 79, 181], [201, 149, 43], [181, 71, 122], [92, 138, 46]]


def _regions(G, geom, ctx, nodes, k=5) -> list[dict]:
    """길이 가중 k-평균(결정적 초기값)으로 묶고, 기대 미끄러짐이 큰 순으로 정렬. 각 권역: 구간·중심·반경(m)."""
    nl = sorted(nodes, key=str)
    if not nl:
        return []
    xy = np.array([[G.nodes[n]["lon"] * math.cos(math.radians(G.nodes[n]["lat"])), G.nodes[n]["lat"]] for n in nl])
    w = np.array([max(G.nodes[n].get("length_m") or 1.0, 1.0) for n in nl])
    k = min(k, len(nl))
    cen = [xy[int(np.argmax(w))]]
    while len(cen) < k:
        dmin = np.min([np.hypot(*(xy - c).T) for c in cen], axis=0)
        cen.append(xy[int(np.argmax(dmin))])
    cen = np.array(cen)
    for _ in range(30):
        lab = np.argmin([np.hypot(*(xy - c).T) for c in cen], axis=0)
        cen = np.array([np.average(xy[lab == g], axis=0, weights=w[lab == g]) if (lab == g).any() else cen[g]
                        for g in range(k)])
    groups = [{n for n, l_ in zip(nl, lab) if l_ == g} for g in range(k)]
    groups = [g_ for g_ in groups if g_]

    def _circ(mem):
        pts = [p_ for r in _paths(G, geom, mem, C_SEL, 1) for p_ in r["path"]]
        lo_, la_ = float(np.mean([p_[0] for p_ in pts])), float(np.mean([p_[1] for p_ in pts]))
        kx = 111_320 * math.cos(math.radians(la_))
        dd = np.hypot((np.array([p_[0] for p_ in pts]) - lo_) * kx, (np.array([p_[1] for p_ in pts]) - la_) * 111_320)
        rad = float(np.percentile(dd, 80)) + 30            # 바깥 몇 개는 원 밖에 두고 핵심 범위만
        return {"nodes": mem, "lon": lo_, "lat": la_, "rad": float(np.clip(rad, 60, 320)),
                "ef": sum(ctx.risk[n] * ctx.flow[n] for n in mem)}

    out = [_circ(g_) for g_ in groups]
    while True:                                           # 원이 겹치면 한 권역으로 합친다
        hit = None
        for a_ in range(len(out)):
            for b_ in range(a_ + 1, len(out)):
                A, Bq = out[a_], out[b_]
                kx = 111_320 * math.cos(math.radians(A["lat"]))
                d_ = math.hypot((A["lon"] - Bq["lon"]) * kx, (A["lat"] - Bq["lat"]) * 111_320)
                if d_ < (A["rad"] + Bq["rad"]) * 0.9:
                    hit = (a_, b_)
                    break
            if hit:
                break
        if not hit:
            break
        a_, b_ = hit
        merged = _circ(out[a_]["nodes"] | out[b_]["nodes"])
        out = [o for q, o in enumerate(out) if q not in hit] + [merged]
    out.sort(key=lambda r: -r["ef"])
    return out


def _in_region(G, reg, n) -> bool:
    kx = 111_320 * math.cos(math.radians(reg["lat"]))
    return math.hypot((G.nodes[n]["lon"] - reg["lon"]) * kx, (G.nodes[n]["lat"] - reg["lat"]) * 111_320) <= reg["rad"]


def _region_layers(regs, labels, lid, strong=None) -> list:
    strong = strong or [False] * len(regs)
    rows = [{"p": [r["lon"], r["lat"]], "lp": [r["lon"], r["lat"] + r["rad"] / 111_320], "r": r["rad"],
             "col": CL_COL[k_ % len(CL_COL)], "t": labels[k_], "w": 4.0 if strong[k_] else 1.8}
            for k_, r in enumerate(regs)]
    return [pdk.Layer("ScatterplotLayer", rows, id=f"{lid}-ring", get_position="p", get_radius="r",
                      radius_units='"meters"', filled=False, stroked=True, get_line_color="col",
                      get_line_width="w", line_width_units='"pixels"', pickable=False),
            pdk.Layer("TextLayer", rows, id=f"{lid}-txt", get_position="lp", get_text="t", get_size=12,
                      size_units='"pixels"', get_color="col", font_weight=700, get_pixel_offset=[0, -10],
                      character_set='"auto"', font_family='"Apple SD Gothic Neo, Noto Sans KR, sans-serif"',
                      font_settings={"sdf": True}, outline_width=3, outline_color=[255, 255, 255, 230])]


@st.dialog("시나리오 추가")
def _new_scenario():
    """재배치(예산 × δ 전수 탐색에서) 또는 추가 설치 시나리오를 더한다 — 지도·비교에 함께 나온다."""
    budgets_ = sorted(gdf["_B"].unique())
    curB_ = min(budgets_, key=lambda b: abs(b - cur["spent_won"]))
    user_sc = st.session_state.setdefault("demo_scen", [])
    kind = st.radio("방식", ["재배치", "추가 설치"], horizontal=True,
                    help="재배치: 예산 전체로 신규 배치 · 추가 설치: 현행 열선 유지 후 예산만큼 추가")
    if kind == "재배치":
        Bn = st.select_slider("예산", options=budgets_, value=curB_,
                              format_func=lambda b: f"{fv(b/1e8, U_EOK)}" + (" (현행)" if b == curB_ else ""))
        knee_ = R.grid_summary(gdf, "감소%_하류통행").set_index("_B").at[Bn, "하한δ"]
        dops = sorted(gdf.loc[gdf["_B"] == Bn, "δ"])
        dn = st.select_slider("δ", options=dops, value=knee_ if knee_ in dops else 1.0,
                              format_func=lambda v: f"{v:g}" + (" (전환점)" if v == knee_ else ""))
    else:
        Bn = st.select_slider("추가 예산", options=[1e8, 2e8, 3e8, 5e8, 7.5e8, 10e8, 15e8, round(cur["spent_won"], -6)],
                              value=5e8, format_func=lambda b: f"{fv(b/1e8, U_EOK)}")
        dn = st.select_slider("δ", options=[0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0], value=1.0,
                              format_func=lambda v: f"{v:g}")
    name = st.text_input("이름", value=f"S{len(user_sc) + 3}")
    if st.button("추가", type="primary", use_container_width=True):
        user_sc.append((name, ("추가 " if kind == "추가 설치" else "") + f"{fv(Bn/1e8, U_EOK)} · δ {dn:g}", kind,
                        float(Bn), float(dn)))
        # 위젯 값은 다음 실행 맨 앞에서 반영 — 추가한 방식의 화면으로 이동하고 해당 시나리오를 띄운다
        st.session_state["demo_pend"] = (kind, name, float(Bn), float(dn))
        st.rerun()
    if user_sc:
        st.caption("추가한 시나리오: " + " · ".join(f"{n} ({k}, {sb})" for n, sb, k, _, _ in user_sc))
        if st.button("추가한 시나리오 모두 지우기", type="tertiary"):
            st.session_state["demo_scen"] = []
            st.rerun()


# ── 시나리오 비교 (발표 표 형식) ─────────────────────────────────────
def _scenario_section(num: int, fnum: int = 11, live: tuple | None = None):
    st.header(f"{num}. 시나리오 비교", help="재배치: 예산 전체로 신규 선정 · 추가 설치: 현행 열선 유지 후 예산만큼 추가(예산 = 현행 + 추가) · S1·S2: 발표 시나리오")
    budgets_ = sorted(gdf["_B"].unique())
    curB_ = min(budgets_, key=lambda b: abs(b - cur["spent_won"]))
    s2B_ = min(budgets_, key=lambda b: abs(b - 1.3 * cur["spent_won"]))
    base_sc = [("S1 · 재배치", "예산 동결", "재배치", curB_, 4.0), ("S2 · 효율 최대", "예산 +30%", "재배치", s2B_, 5.0)]
    user_sc = st.session_state.setdefault("demo_scen", [])

    cols = [("현행 실제", "", {"B": cur["spent_won"], "d": None, "n": len(cur_links4), "len": cur["length_m"],
                              "ben": cur["benefit"], "bnd": cur["boundary"], "exp": cur["exposure"]})]
    sc_list = base_sc + list(user_sc)
    LIVE = "현재 설정"
    if live is not None:                                 # 화면에서 지금 고른 조건 — 이미 목록에 같은 조건이 있으면 생략
        lk, lB, ld = live
        if not any(k_ == lk and abs(b_ - lB) < 1e6 and d_ == ld for _, _, k_, b_, d_ in sc_list):
            sc_list = sc_list + [(LIVE, ("추가 " if lk == "추가 설치" else "") + f"{fv(lB/1e8, U_EOK)} · δ {ld:g}",
                                  lk, float(lB), float(ld))]
    for name, sub, kind, Bv, dv_ in sc_list:
        if kind == "재배치":
            g = gdf[(gdf["_B"] == Bv) & (gdf["δ"] == dv_)]
            if not len(g):
                continue
            g = g.iloc[0]
            v = {"B": Bv, "d": dv_, "n": int(g["선정"]), "len": float(g["연장m"]), "ben": float(g["경사위험방지"]),
                 "bnd": int(g["위험경계"]), "exp": float(g["전이위험_하류통행"])}
        else:
            a = _addition(float(Bv), float(dv_))
            v = {"B": cur["spent_won"] + Bv, "d": dv_, "n": len(cur_links4) + len(a["new"]),
                 "len": a["total"]["length_m"], "ben": a["total"]["benefit"], "bnd": a["total"]["boundary"],
                 "exp": a["total"]["exposure"]}
        cols.append((name, sub, v))
    pct = lambda b: "" if abs(b - cur["spent_won"]) < 1e6 else f" ({100*(b/cur['spent_won']-1):+.0f}%)"  # noqa: E731
    rows_ = [
        ("예산", [f"{fv(v['B']/1e8, U_EOK)}{pct(v['B'])}" for _, _, v in cols], False),
        ("δ", ["—" if v["d"] is None else f"{v['d']:.1f}" for _, _, v in cols], False),
        ("선정 구간", [f"{v['n']:,}" for _, _, v in cols], False),
        ("설치 연장", [f"{fv(v['len']/1000, U_KM)}" for _, _, v in cols], False),
        ("경사위험방지", [f"{v['ben']:,.1f}" for _, _, v in cols], True),
        ("현행 대비", [f"{fv(v['ben']/max(cur['benefit'],1e-9), U_X)}".replace("1.0배", "1배") for _, _, v in cols], True),
        ("경계수", [f"{v['bnd']}" for _, _, v in cols], True),
        ("하류 전이위험", [f"{v['exp']:,.1f}" for _, _, v in cols], True),
    ]
    names = [n for n, _, _ in cols]
    long_ = pd.DataFrame([{"시나리오": n, "지표": lab, "값": val}
                          for n, _, v in cols
                          for lab, val in (("경사위험 방지", v["ben"]), ("위험경계 (곳)", v["bnd"]),
                                           ("하류 전이위험", v["exp"]))])
    # 2차원 — 가로: 경사위험 방지(클수록 좋음), 세로: 하류 전이위험(작을수록 좋음), 배경: 전수 탐색의 모든 해
    sp_ = pd.DataFrame([{"시나리오": n, "부제": sb, "경사위험 방지": v["ben"], "하류 전이위험": v["exp"],
                         "위험경계": v["bnd"], "예산": v["B"] / 1e8} for n, sb, v in cols])
    cloud = gdf[["_B", "δ", "경사위험방지", "전이위험_하류통행"]].assign(예산=gdf["_B"] / 1e8).rename(columns={"경사위험방지": "경사위험 방지",
                                                          "전이위험_하류통행": "하류 전이위험"})
    # 현행 = 회색, 발표 시나리오 S1·S2 = 앱 주색(빨강) 계열, 추가한 시나리오 = 남색 계열
    SC_PAL = [COL_NOW, "#E8806B", COL_PRIMARY, "#2E3A59", "#5B6B8C", "#8A97B5", "#B5BFD3"]
    COL_LIVE = "#0F8B8D"                                  # 현재 설정 = 청록 (다른 시나리오와 구분)
    _rest = iter(SC_PAL)
    rng_ = [COL_LIVE if n == LIVE else next(_rest) for n in names]
    sc2 = alt.Color("시나리오:N", scale=alt.Scale(domain=names, range=rng_), legend=None)
    bgc = alt.Chart(cloud).mark_circle(size=22, opacity=0.35).encode(
        x=alt.X("경사위험 방지:Q", title="경사위험 방지 → 클수록 우수"),
        y=alt.Y("하류 전이위험:Q", title="하류 전이위험 ↓ 작을수록 우수"),
        color=alt.Color("예산:Q", scale=alt.Scale(scheme="greys", domain=[cloud["예산"].min() - 6, cloud["예산"].max()]),
                        legend=alt.Legend(title="예산 (억) · 전수 탐색", orient="top-left", gradientLength=120)),
        tooltip=[alt.Tooltip("예산:Q", title="예산 (억)", format=d3(U_EOK)), "δ:Q", alt.Tooltip("경사위험 방지:Q", format=",.0f"),
                 alt.Tooltip("하류 전이위험:Q", format=",.1f")])
    # 동일 예산선 — 같은 예산에서 δ 를 바꿔 얻은 해를 δ 순으로 이은 선 (예산선마다 파레토 프런트)
    ln_all = alt.Chart(cloud).mark_line(strokeWidth=0.8, opacity=0.35).encode(
        x="경사위험 방지:Q", y="하류 전이위험:Q", detail="예산:Q", order="δ:Q",
        color=alt.Color("예산:Q", scale=alt.Scale(scheme="greys", domain=[cloud["예산"].min() - 6, cloud["예산"].max()]),
                        legend=None))
    key_b = [(curB_ / 1e8, f"현행 예산선 {fv(curB_/1e8, U_EOK)}"), (s2B_ / 1e8, f"+30% 예산선 {fv(s2B_/1e8, U_EOK)}")]
    kl = pd.concat([cloud[np.isclose(cloud["예산"], b_)].assign(선=lab_) for b_, lab_ in key_b])
    ln_key = alt.Chart(kl).mark_line(strokeWidth=2, strokeDash=[5, 3], color="#5B6576").encode(
        x="경사위험 방지:Q", y="하류 전이위험:Q", detail="선:N", order="δ:Q")
    kl_lab = kl.sort_values("δ").groupby("선").head(1)
    ln_lab = (alt.Chart(kl_lab[kl_lab["선"] == key_b[0][1]]).mark_text(align="right", dx=-6, dy=-4, fontSize=11,
                                                                     color="#5B6576")
              .encode(x="경사위험 방지:Q", y="하류 전이위험:Q", text="선:N")
              + alt.Chart(kl_lab[kl_lab["선"] == key_b[1][1]]).mark_text(align="left", dx=6, dy=10, fontSize=11,
                                                                          color="#5B6576")
              .encode(x="경사위험 방지:Q", y="하류 전이위험:Q", text="선:N"))
    if live is not None and live[0] == "추가 설치" and any(n == LIVE for n in names):
        # 같은 총예산(현행 + 추가)에서 — 청록 실선: 추가 설치(현행 고정, δ별), 청록 점선: 처음부터 재배치(δ별)
        # 두 선의 간격 = 현행 열선 위치에 묶인 비용
        totB = (cur["spent_won"] + live[1]) / 1e8
        nb = min(cloud["예산"].unique(), key=lambda b_: abs(b_ - totB))
        ll_ = cloud[np.isclose(cloud["예산"], nb)].sort_values("δ")
        ac_ = pd.DataFrame([{"δ": d_, "경사위험 방지": a_["total"]["benefit"], "하류 전이위험": a_["total"]["exposure"]}
                            for d_ in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
                            for a_ in [_addition(float(live[1]), d_)]])
        ln_key = (ln_key
                  + alt.Chart(ll_).mark_line(strokeWidth=2, strokeDash=[5, 3], color=COL_LIVE).encode(
                      x="경사위험 방지:Q", y="하류 전이위험:Q", order="δ:Q")
                  + alt.Chart(ac_).mark_line(strokeWidth=2.2, color=COL_LIVE, point=alt.OverlayMarkDef(size=18, color=COL_LIVE))
                  .encode(x="경사위험 방지:Q", y="하류 전이위험:Q", order="δ:Q",
                          tooltip=[alt.Tooltip("δ:Q", format="~g"), alt.Tooltip("경사위험 방지:Q", format=",.0f"),
                                   alt.Tooltip("하류 전이위험:Q", format=",.1f")]))
        lab_ = pd.DataFrame([
            {**ll_.iloc[-1][["경사위험 방지", "하류 전이위험"]].to_dict(), "t": f"재배치 · 총 {fv(nb, U_EOK)}"}])
        lab2_ = pd.DataFrame([{**ac_.iloc[0][["경사위험 방지", "하류 전이위험"]].to_dict(),
                               "t": f"추가 설치 · 총 {fv(totB, U_EOK)}"}])
        ln_lab = (ln_lab
                  + alt.Chart(lab_).mark_text(align="left", dx=8, dy=4, fontSize=11, fontWeight="bold", color=COL_LIVE)
                  .encode(x="경사위험 방지:Q", y="하류 전이위험:Q", text="t:N")
                  + alt.Chart(lab2_).mark_text(align="right", dx=-8, dy=-2, fontSize=11, fontWeight="bold", color=COL_LIVE)
                  .encode(x="경사위험 방지:Q", y="하류 전이위험:Q", text="t:N"))
    pts2 = alt.Chart(sp_).encode(x="경사위험 방지:Q", y="하류 전이위험:Q")
    scat = (ln_all + ln_key + ln_lab + bgc + pts2.mark_point(filled=True, size=170, stroke="white", strokeWidth=1.5, opacity=1).encode(
                color=sc2, tooltip=["시나리오", alt.Tooltip("부제:N", title="조건"), alt.Tooltip("경사위험 방지:Q", format=",.1f"),
                                    alt.Tooltip("하류 전이위험:Q", format=",.1f"), "위험경계"])
            + alt.Chart(sp_[sp_["시나리오"] != LIVE]).mark_text(align="left", dx=10, dy=-8, fontSize=12, fontWeight="bold",
                                                               color=INK).encode(x="경사위험 방지:Q", y="하류 전이위험:Q", text="시나리오:N")
            + alt.Chart(sp_[sp_["시나리오"] == LIVE]).mark_text(align="right", dx=-10, dy=14, fontSize=12, fontWeight="bold",
                                                               color=COL_LIVE).encode(x="경사위험 방지:Q", y="하류 전이위험:Q", text="시나리오:N"))
    lc_, rc_ = st.columns([2.1, 1.1], gap="medium")
    lc_.altair_chart(scat.properties(height=470), use_container_width=True)
    with lc_:
        _fig(fnum, "우하단일수록 우수 — 동일 예산선상에서 S1·S2는 현행 대비 편익이 크고 전이위험이 작음",
             info="가로 경사위험 방지 · 세로 하류 전이위험\n회색 점·선: 전수 탐색(예산 × δ)의 재배치 해와 동일 예산선, "
                  "진할수록 큰 예산 · 점선: 현행·+30% 예산선\n"
                  "S1·S2: 발표 시나리오 · 추가 설치 시나리오: 현행 열선 유지 후 예산만큼 추가한 결과(예산 = 현행 + 추가)\n"
                  "현재 설정(청록): 위 슬라이더·시나리오 선택값을 즉시 반영, 목록에 같은 조건이 있으면 생략\n"
                  "청록 실선: 추가 설치(현행 고정 + 추가 예산)를 δ별로 이은 선 · 청록 점선: 같은 총예산의 재배치 예산선\n"
                  "두 선의 간격: 현행 열선 위치에 묶인 예산의 효과 손실")
    short = {n: n.split(" · ")[0].replace("현행 실제", "현행") for n in names}
    long_s = long_.assign(이름=long_["시나리오"].map(short))
    rc_.markdown("<div class='rp-fig' style='margin:0'>지표별 비교 " + _tip(
        "경사위험 방지: 선정 구간의 기대 미끄러짐(낙상 확률 × 평균 유동인구) 합\n"
        "위험경계: 상류에만 열선이 설치되고 하류는 미설치인 경계쌍 수\n"
        "하류 전이위험: 남은 경계쌍마다 하류 유동인구 × 하류 낙상 확률의 합(발표 표 기준)") + "</div>",
        unsafe_allow_html=True)
    # 지표마다 얇은 한 줄 — 같은 축 위에 현행·S1·S2 점 (세 줄을 위아래로)
    for lab, fmt, better in [("경사위험 방지", ",.0f", "클수록 우수"), ("위험경계 (곳)", ",.0f", "작을수록 우수"),
                             ("하류 전이위험", ",.0f", "작을수록 우수")]:
        d_ = long_s[long_s["지표"] == lab].copy().sort_values("값")
        d_["v"] = d_["값"].map(lambda v: f"{v:{fmt}}")
        hi = float(d_["값"].max()) * 1.12
        ax = alt.X("값:Q", title=None, scale=alt.Scale(domain=[0, hi], nice=False),
                   axis=alt.Axis(labels=False, ticks=False, domain=False, grid=False))
        line = alt.Chart(pd.DataFrame({"a": [0], "b": [hi]})).mark_rule(color="#D5DAE1", strokeWidth=3).encode(
            x=alt.X("a:Q", scale=alt.Scale(domain=[0, hi], nice=False), axis=None), x2="b:Q")
        dots = alt.Chart(d_).mark_circle(size=170, opacity=1, stroke="white", strokeWidth=1.5).encode(
            x=ax, color=sc2, tooltip=["시나리오", alt.Tooltip("값:Q", title=lab, format=fmt)])
        # 이름은 위, 수치는 아래, 점 가운데 정렬. 라벨이 겹치면 겹친 무리만 좌우로 펼친 뒤 무리 중심을 점들 중심에 맞춘다
        W_ = 330.0                                         # 줄 차트 대략 폭(px)
        xs = [v / hi * W_ for v in d_["값"]]
        ws = [max(len(n_) * 11.5, len(v_) * 7.0) + 6 for n_, v_ in zip(d_["이름"], d_["v"])]
        ps = list(xs)
        for q in range(1, len(ps)):
            ps[q] = max(ps[q], ps[q - 1] + (ws[q - 1] + ws[q]) / 2)
        q = 0
        while q < len(ps):                                 # 맞닿은 무리별로 가운데 정렬
            r = q
            while r + 1 < len(ps) and ps[r + 1] - ps[r] <= (ws[r] + ws[r + 1]) / 2 + 0.5:
                r += 1
            off = sum(ps[k] - xs[k] for k in range(q, r + 1)) / (r - q + 1)
            for k in range(q, r + 1):
                ps[k] -= off
            q = r + 1
        d_["sh"] = [round(p_ - x_, 1) for p_, x_ in zip(ps, xs)]
        txts = []
        for _, row_ in d_.iterrows():
            one = d_[d_["시나리오"] == row_["시나리오"]]
            txts.append(alt.Chart(one).mark_text(dy=-14, dx=float(row_["sh"]), align="center", fontSize=11,
                                                 fontWeight="bold", color=INK).encode(x=ax, text="이름:N"))
            txts.append(alt.Chart(one).mark_text(dy=16, dx=float(row_["sh"]), align="center", fontSize=11,
                                                 color="#5B6576").encode(x=ax, text="v:N"))
        rc_.markdown(f"<div style='font-size:0.82rem;font-weight:600;color:{INK};margin:0.6rem 0 0 0'>"
                     f"{lab.replace(' (건)', '').replace(' (곳)', '')} <span style='font-weight:400;color:#8A93A3'>· {better}</span></div>",
                     unsafe_allow_html=True)
        rc_.altair_chart(alt.layer(line, dots, *txts).properties(height=78, padding={"top": 18, "bottom": 18, "left": 6, "right": 6}),
                         use_container_width=True)
    with st.expander("수치 표"):
        st.dataframe(pd.DataFrame({lab: vals for lab, vals, _ in rows_}, index=[f"{n} {sb}".strip() for n, sb, _ in cols]),
                     use_container_width=True)


M_REL, M_ADD = "재배치 (발표 S1 · S2)", "추가 설치 (현행 열선 유지)"
MODES = [M_REL, M_ADD]                                # 재배치가 기본(왼쪽), 추가 설치는 다음
_pend = st.session_state.pop("demo_pend", None)       # 시나리오 추가 직후: 해당 방식으로 이동
if _pend:
    _k, _n, _b, _d = _pend
    if _k == "추가 설치":
        st.session_state["demo_omode"] = M_ADD
        st.session_state["demo_badd"], st.session_state["demo_dadd"] = _b, _d
    else:
        st.session_state["demo_omode"] = M_REL
        st.session_state["demo_sc_pick"] = _n
mh = st.columns([3.25, 1.45, 5.3], gap="small", vertical_alignment="center")
with mh[0]:
    try:
        omode = st.segmented_control("방식", MODES, default=MODES[0], required=True, key="demo_omode",
                                     label_visibility="collapsed")
    except TypeError:
        omode = st.radio("방식", MODES, horizontal=True, key="demo_omode", label_visibility="collapsed")
if mh[1].button("＋ 시나리오 추가", key="scen_add_top", use_container_width=True,
                help="추가 설치 또는 재배치 조건으로 시나리오를 추가함. 추가한 시나리오는 시나리오 비교에 함께 표시됨"):
    _new_scenario()

cur_links4 = set(R.M.installed_links(G, golmok_only=True))
if omode == M_ADD:
    st.header("5. 추가 설치 — 현행 열선 유지",
              help="현행 열선을 유지한 채 추가 예산 범위에서 신규 구간을 선정함. "
                   "편익 = 낙상 확률 × 평균 유동인구, 벌점 = δ × 잔존 경계쌍의 하류 위험. "
                   f"설치비는 m당 {fv(R.M.COST_PER_M/1e4, U_MANWON)}으로 환산함.")
    heat4 = [n for n in G.nodes() if G.nodes[n].get("heating_installed_precise")]
    mapc, stat = st.columns([2.6, 1], gap="large")
    b_opts = [1e8, 2e8, 3e8, 5e8, 7.5e8, 10e8, 15e8, round(cur["spent_won"], -6), round(1.3 * cur["spent_won"], -6)]
    d_opts = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
    if os.environ.get("DEMO_WARM"):          # 캐시 미리 채우기: DEMO_WARM=1 로 한 번 열면 모든 조합을 계산해 저장
        for _b in b_opts:
            for _d in d_opts:
                _addition(float(_b), float(_d))
    with stat:
        B_add = st.select_slider("추가 예산", options=b_opts, value=5e8, key="demo_badd",
                                 format_func=lambda v: f"{fv(v/1e8, U_EOK)}".replace(".00억", "억")
                                 + (" (현행만큼)" if abs(v - cur['spent_won']) < 1e6 else ""),
                                 help=f"m당 {fv(R.M.COST_PER_M/1e4, U_MANWON)} 기준 길이로 환산")
        d_add = st.select_slider("전이위험 가중치 δ", options=d_opts, value=1.0,
                                 key="demo_dadd", format_func=lambda v: f"{v:g}",
                                 help="δ = 0: 기대 미끄러짐만 최대화. δ 증가 시 기존 열선 하류를 연속 설치하여 경계쌍을 해소함.")
        # 추천안 — 미리 계산해 둔 조합에서 고름 (누르면 슬라이더가 그 값으로)
        #   편익 우선: 위험경계를 현행 이하로 유지하는 범위에서 경사위험 방지 최대
        #   경계 감소 우선: 위험경계를 최소화하는 δ (편익 감소 감수)
        cur_b = round(cur["spent_won"], -6)
        REC_SETS = {False: [("소규모", 2e8, 3.0), ("보통", 5e8, 2.0), ("대규모", cur_b, 4.0)],
                    True: [("소규모", 2e8, 8.0), ("보통", 5e8, 6.0), ("대규모", cur_b, 8.0)]}

        def _set_rec(b_, d_):
            st.session_state["demo_badd"], st.session_state["demo_dadd"] = b_, d_

        st.markdown("<div class='rp-fig' style='margin:0.2rem 0 0.1rem 0'>추천안 " + _tip(
            "편익 우선: 위험경계를 현행 이하로 유지하는 범위에서 경사위험 방지가 최대인 δ\n"
            "경계 감소 우선: 위험경계를 최소화하는 δ(경사위험 방지 일부 감소)\n"
            "대규모: 현행 열선 예산과 동일한 금액을 추가 투입\n선택 시 위 예산·δ 슬라이더에 반영됨") + "</div>",
            unsafe_allow_html=True)
        for cut_, gname in ((False, "편익 우선"), (True, "경계 감소 우선")):
            st.markdown(f"<div class='rp-fig' style='margin:0.35rem 0 0.15rem 0;font-weight:600'>{gname}</div>",
                        unsafe_allow_html=True)
            for nm_, b_, d_ in REC_SETS[cut_]:
                r_ = _addition(float(b_), float(d_))
                on_ = abs(B_add - b_) < 1e6 and d_add == d_
                st.button(f"**{nm_}** · 추가 {fv(b_/1e8, U_EOK).replace('.00억', '억')} · δ {d_:g} · "
                          f"경계 {r_['base']['boundary']} → {r_['total']['boundary']}",
                          key=f"rec_{nm_}_{int(cut_)}", on_click=_set_rec, args=(b_, d_), use_container_width=True,
                          type="primary" if on_ else "secondary",
                          help=f"경사위험 방지 {r_['total']['benefit']:,.0f} (현행 {r_['base']['benefit']:,.0f})")
    ra = _addition(float(B_add), float(d_add))
    lut = {str(n): n for n in G.nodes()}
    new = {lut[k] for k in map(str, ra["new"]) if k in lut}
    tot, base = ra["total"], ra["base"]
    if ra.get("approx"):
        st.warning("최적화 솔버 실행 불가로 근사 계산(효율 순 선택) 결과를 표시함.")
    def _add_metrics():                                  # 지도 아래 한 줄
        mm = st.columns(4)
        _metric(mm[0], "추가 구간", f"{len(new)}곳", f"{fv(ra['add_len_m']/1000, U_KM)} · {fv(ra['add_won']/1e8, U_EOK)}")
        _metric(mm[1], "경사위험 방지", f"{tot['benefit']:,.0f}",
                f"+{ra['add_benefit']:,.0f} · 현행의 {fv(tot['benefit']/max(base['benefit'],1e-9), U_X)}")
        _metric(mm[2], "위험경계", f"{tot['boundary']}곳", good=f"{tot['boundary'] - base['boundary']:+d}곳 (현행 {base['boundary']}곳)")
        _metric(mm[3], "하류 전이위험", f"{tot['exposure']:,.1f}",
                good=f"{100*(tot['exposure']/max(base['exposure'],1e-9)-1):+.0f}% (현행 {base['exposure']:,.1f})")
    # 권역 — 신규 구간을 위치 기준 5개로 묶어 원으로 표시, 이름표에 권역 안 경계 수 변화
    regs = _regions(G, geom, ctx, new, 5)
    b_before, b_after = _bounds(ctx.D_all, cur_links4), _bounds(ctx.D_all, cur_links4 | new)
    cnt = [(sum(1 for _, j_ in b_before if _in_region(G, r, j_)), sum(1 for _, j_ in b_after if _in_region(G, r, j_)))
           for r in regs]
    keep = [q for q, r in enumerate(regs) if len(r["nodes"]) >= 2 or cnt[q][0] != cnt[q][1]]   # 한 구간뿐이고 변화 없는 권역은 생략
    regs, cnt = [regs[q] for q in keep], [cnt[q] for q in keep]
    labs = [f"권역 {k_ + 1} · 경계 {a0} > {a1}" for k_, (a0, a1) in enumerate(cnt)]
    strong = [a1 < a0 for a0, a1 in cnt]
    with mapc:
        ly = [_path_layer(_paths(G, geom, golmok, C_BG, 1.4), "a-bg"),
              _path_layer(_dash_rows(_paths(G, geom, heat4, C_HEAT, 4, "현행 열선")), "a-heat"),
              _path_layer(_paths(G, geom, new, C_SEL, 6, "추가 설치"), "a-new"),
              *_boundary_layers(G, b_after, "a"),
              *_region_layers(regs, labs, "cl", strong)]
        st.pydeck_chart(_deck(G, OUT4, ly, 600, 14.0), use_container_width=True, height=600)
    _fig(6, "파란 점선: 현행 열선(유지) · 주황: 추가 설치 구간 · 남색 원: 추가 후에도 남는 경계쌍의 하류 · "
            "큰 원: 추가 설치 권역",
         info="권역: 추가 설치 구간을 위치 기준 길이 가중 k-평균으로 최대 5개 군집화, 기대 미끄러짐 내림차순\n"
              "경계 a > b: 권역 내 하류 경계쌍 수(설치 전 > 설치 후), 굵은 원은 감소 권역\n"
              "편익: 낙상 확률 × 평균 유동인구 · 벌점: δ × 잔존 경계쌍의 하류 위험")
    _add_metrics()
    st.markdown("<div class='rp-fig' style='margin:-0.4rem 0 0.6rem 0'>경사위험 방지 = Σ 낙상 확률 × 평균 유동인구 — "
                "평일 06~11시 기대 미끄러짐 인원에 비례하는 상대 비교 지표 " + _tip(
                    "낙상 확률(0~1): 빙판 경사 1회 통과 시 미끄러질 확률. 평균 유동인구: B030 추정 보행량.\n"
                    "두 값의 곱은 기대 미끄러짐 인원에 해당하나, 결빙 일수 및 실제 결빙 여부를 반영하지 않으므로 "
                    "절대 건수가 아닌 배치 간 비교 지표로 해석함.") + "</div>", unsafe_allow_html=True)

    if new:
        nd = pd.DataFrame([{
            "행정동": G.nodes[n].get("dong"), "구간": str(G.nodes[n].get("link_id") or n),
            "길이 (m)": round(G.nodes[n].get("length_m") or 0),
            "경사도 (%)": None if G.nodes[n].get("slope_pct") is None else round(G.nodes[n].get("slope_pct"), 1),
            "평균 유동인구": round(ctx.flow[n], 1), "기대 미끄러짐": round(ctx.risk[n] * ctx.flow[n], 1),
            "현행 열선과 이어짐": any(m in cur_links4 for m in G.neighbors(n)),
            "로드뷰": f"https://map.kakao.com/link/roadview/{G.nodes[n]['lat']:.6f},{G.nodes[n]['lon']:.6f}",
        } for n in new]).sort_values("기대 미끄러짐", ascending=False).reset_index(drop=True)
        nd.insert(0, "순위", range(1, len(nd) + 1))
        with st.expander(f"설치 구간 안내 — {len(nd)}곳 (기대 미끄러짐 순)"):
            st.dataframe(nd, hide_index=True, use_container_width=True,
                         column_config={"로드뷰": st.column_config.LinkColumn("로드뷰", display_text="열기")})
    _scenario_section(6, 7, live=("추가 설치", float(B_add), float(d_add)))
    _footer()
    st.stop()

st.header("5. 최적 배치 — 재배치", help="현행 열선을 후보에서 제외하고 예산 전체로 재선정한 배치(동일 예산의 모형 기반 집행 가정). 결과는 예산 × δ 전수 탐색(data/sensitivity_grid.parquet)에서 꺼냄")
budgets = sorted(gdf["_B"].unique())
curB = min(budgets, key=lambda b: abs(b - cur["spent_won"]))
s2B = min(budgets, key=lambda b: abs(b - 1.3 * cur["spent_won"]))
summ = R.grid_summary(gdf, "감소%_하류통행").set_index("_B")
SCEN = {"S1 · 재배치 (예산 동결, δ = 4)": (curB, 4.0),
        "S2 · 효율 최대 (예산 +30%, δ = 5)": (s2B, 5.0)}
for nm_, sb_, kd_, Bv_, dv_ in st.session_state.get("demo_scen", []):
    if kd_ == "재배치":
        SCEN[f"{nm_} · {sb_}"] = (Bv_, dv_)
pick = st.session_state.pop("demo_sc_pick", None)
if pick:
    st.session_state["demo_sc"] = next((k for k in SCEN if k.startswith(pick + " · ")), list(SCEN)[0])
if st.session_state.get("demo_sc") not in SCEN:
    st.session_state["demo_sc"] = list(SCEN)[0]
sc = st.radio("시나리오", list(SCEN), horizontal=True, key="demo_sc", label_visibility="collapsed")
B, dv = SCEN[sc]
if dv == 0:                                             # δ=0 이면 제안 = 위험×통행량
    dv = 0.0
line = gdf[gdf["_B"] == B].sort_values("δ")
r0 = line[line["δ"] == 0].iloc[0]
r1 = line[line["δ"] == dv].iloc[0]
S0, S1 = R.grid_selection(ctx, r0), R.grid_selection(ctx, r1)

regs_r = _regions(G, geom, ctx, S1, 6)
bd0, bd1 = _bounds(ctx.D_all, S0), _bounds(ctx.D_all, S1)
cnt0 = [sum(1 for _, j_ in bd0 if _in_region(G, r_, j_)) for r_ in regs_r]
cnt1 = [sum(1 for _, j_ in bd1 if _in_region(G, r_, j_)) for r_ in regs_r]
_keep = [q for q, r_ in enumerate(regs_r) if len(r_["nodes"]) >= 2 or cnt0[q] != cnt1[q]]
regs_r, cnt0, cnt1 = [regs_r[q] for q in _keep], [cnt0[q] for q in _keep], [cnt1[q] for q in _keep]
lab_a = [f"권역 {k_ + 1} · 경계 {c0}" for k_, c0 in enumerate(cnt0)]
lab_b = [f"권역 {k_ + 1} · 경계 {c1}" + (f" (-{c0 - c1})" if c1 < c0 else "") for k_, (c0, c1) in enumerate(zip(cnt0, cnt1))]
strong_b = [c1 < c0 for c0, c1 in zip(cnt0, cnt1)]
m = st.columns(2)
for col, (lab, S, r, key) in zip(m, [("위험×통행량 (δ = 0)", S0, r0, "a"), (f"제안 δ = {dv:g}", S1, r1, "b")]):
    with col:
        st.markdown(f"**{lab}**")
        q = st.columns(3)
        _metric(q[0], "경사위험 방지", f"{r['경사위험방지']:,.1f}",
                f"현행 대비 {fv(r['경사위험방지']/max(cur['benefit'],1e-9), U_X)}"
                + ("" if key == "a" else f" · δ=0 대비 −{fv(r['편익손실%'], U_PCT)}"))
        _metric(q[1], "위험경계", f"{int(r['위험경계'])}곳",
                good=f"{int(r['위험경계']) - cur['boundary']:+d}곳 (현행 {cur['boundary']}곳 대비)")
        _metric(q[2], "선정 구간", f"{int(r['선정'])}곳", f"{fv(r['연장m']/1000, U_KM)}")
        ly = [_path_layer(_paths(G, geom, golmok, C_BG, 1.5), f"bg{key}"),
              _path_layer(_paths(G, geom, S, C_SEL, 6, "선정 구간"), f"sel{key}"),
              *_boundary_layers(G, _bounds(ctx.D_all, S), f"b{key}"),
              *_region_layers(regs_r, lab_a if key == "a" else lab_b, f"r{key}", None if key == "a" else strong_b)]
        st.pydeck_chart(_deck(G, OUT4, ly, 460, 13.8), use_container_width=True, height=460)
_fig(6, "주황: 열선 선정 구간 · 남색 원: 남는 위험경계의 하류 · 큰 원: 제안 배치의 권역, 굵은 원 = δ = 0보다 경계가 줄어든 곳",
     info="권역: 제안 배치 선정 구간을 위치 기준 길이 가중 k-평균으로 군집화, 두 지도에 동일 적용\n"
          "경계: 권역 내 하류 위험경계 수, (-n)은 δ = 0 대비 감소 수 · 원 반경은 권역 구간의 80% 포함 기준")

# ── 3. 전략별 비교 ───────────────────────────────────────────────────
st.header("6. 전략별 비교", help="경사 기준·통행량 기준: 해당 값 내림차순으로 예산 한도까지 선정  \n위험×통행량(δ=0): 기대 미끄러짐만 최대화한 MILP  \n제안: 하류 전이위험 벌점(δ)을 포함한 MILP")
# ── 6-1. 기준별 소외 사례 — 한 가지 기준만 쓰면 놓치는 곳 ─────────────────
st.markdown("##### 기준별 소외 사례")
ef = {n: ctx.risk[n] * ctx.flow[n] for n in ctx.cand}
TOPK = 30
top = set(sorted(ctx.cand, key=lambda n: ef[n], reverse=True)[:TOPK])
gs = _greedy_sets(float(B))
crit = [("경사 기준", gs["경사 기준"], "경사가 급한 순"),
        ("통행량 기준", gs["통행량 기준"], "유동인구가 많은 순"),
        ("기대값 (위험×통행량)", S0, "낙상 확률 × 평균 유동인구")]
pts_ = []
for lab, S, how in crit:
    for n in ctx.cand:
        st_ = ("상위 30곳 · 포함" if n in top else "선정") if n in S else ("상위 30곳 · 누락" if n in top else "미선정")
        pts_.append({"기준": lab, "경사": ctx.slope[n], "유동인구": ctx.flow[n] + 1, "상태": st_,
                     "기대": ef[n], "동": G.nodes[n].get("dong")})
pdf = pd.DataFrame(pts_)
panels = []
for lab, S, how in crit:
    d_ = pdf[pdf["기준"] == lab]
    hit = TOPK - len(top - S)
    S_n = len(S)
    base_ = alt.Chart(d_).encode(
        x=alt.X("경사:Q", title="경사도 (%)", scale=alt.Scale(domain=[0, 40], clamp=True)),
        y=alt.Y("유동인구:Q", title="평균 유동인구", scale=alt.Scale(type="log")),
        tooltip=[alt.Tooltip("동:N", title="위치"), alt.Tooltip("경사:Q", title="경사도 (%)", format=".1f"),
                 alt.Tooltip("유동인구:Q", title="평균 유동인구", format=d3(U_FLOW)),
                 alt.Tooltip("기대:Q", title="기대 미끄러짐", format=".1f"), "상태"])
    layer = (base_.transform_filter(alt.datum.상태 == "미선정").mark_circle(size=14, color="#D5DAE1", opacity=0.7)
             + base_.transform_filter(alt.datum.상태 == "선정").mark_circle(size=20, color=COL_SEL, opacity=0.75)
             + base_.transform_filter(alt.datum.상태 == "상위 30곳 · 포함").mark_point(
                 size=50, shape="circle", filled=True, fill=COL_SEL, stroke=COL_BND, strokeWidth=1.6, opacity=1)
             + base_.transform_filter(alt.datum.상태 == "상위 30곳 · 누락").mark_point(
                 size=50, shape="circle", filled=False, color=COL_BND, strokeWidth=1.6))
    panels.append(layer.properties(width=228, height=240,
                                   title=alt.TitleParams(f"{lab} — 상위 {TOPK}곳 중 {hit}곳 포함, {TOPK - hit}곳 누락",
                                                         subtitle=f"{how} · 선정 {S_n}구간",
                                                         fontSize=13, subtitleColor="#8A93A3", anchor="start")))
st.markdown(f"<div class='rp-fig' style='margin:0 0 0.3rem 0'>"
            f"<span style='color:{COL_MUTED}'>●</span> 후보 골목길 &nbsp; <span style='color:{COL_SEL}'>●</span> 선정 &nbsp; "
            f"<span style='color:{COL_SEL};-webkit-text-stroke:1.5px {COL_BND}'>●</span> 기대 미끄러짐 상위 {TOPK}곳 · 포함 &nbsp; "
            f"<span style='color:{COL_BND}'>○</span> 상위 {TOPK}곳 · 누락</div>", unsafe_allow_html=True)
st.altair_chart(alt.hconcat(*panels, spacing=18).resolve_scale(y="shared"), use_container_width=True)
_fig(7, f"예산 {fv(B/1e8, U_EOK)} · 경사 기준은 저통행 급경사, 통행량 기준은 완경사에 편중되어 "
        f"기대 미끄러짐 상위 {TOPK}곳(남색 테두리) 일부 누락",
     info=f"점 하나 = 후보 골목길(위험군·열선 미설치)\n상위 {TOPK}곳: 기대 미끄러짐(낙상 확률 × 평균 유동인구)이 가장 큰 {TOPK}구간\n"
          "포함: 해당 기준의 선정에 포함됨 · 누락: 포함되지 않음 · 세로축: 로그 눈금")

# ── 6-2. 예산별 효과 — 같은 그래프에서 기준별로 ────────────────────────
st.markdown("##### 예산별 효과")
picks = tuple(float(summ.at[b, "하한δ"]) for b in budgets)
cv = _budget_curve(tuple(float(b) for b in budgets), picks)
cdom = ["경사 기준", "통행량 기준", "위험×통행량 (δ=0)", "제안 (δ 하한)"]
crng = [PLAN_COLORS["경사 기준"], PLAN_COLORS["통행량 기준"], PLAN_COLORS["위험×통행량"], PLAN_COLORS["제안"]]
cdash = {"경사 기준": [6, 3], "통행량 기준": [2, 3], "위험×통행량 (δ=0)": [1, 0], "제안 (δ 하한)": [1, 0]}
pts = pd.DataFrame([
    {"예산": cur["spent_won"] / 1e8, "경사위험 방지": cur["benefit"], "위험경계": cur["boundary"], "점": "현행"},
    *[{"예산": bb / 1e8, "경사위험 방지": float(gdf[(gdf["_B"] == bb) & (gdf["δ"] == dd)].iloc[0]["경사위험방지"]),
       "위험경계": int(gdf[(gdf["_B"] == bb) & (gdf["δ"] == dd)].iloc[0]["위험경계"]), "점": nm}
      for nm, bb, dd in (("S1", curB, 4.0), ("S2", s2B, 5.0))],
])
cvd = cv.assign(굵기=cv["기준"].map(lambda k: 3.4 if k.startswith("제안") else 2.0))
tip_ = ["기준", alt.Tooltip("예산:Q", title="예산 (억)", format=d3(U_EOK)),
        alt.Tooltip("경사위험 방지:Q", title="경사위험 방지", format=",.1f"),
        alt.Tooltip("위험경계:Q", title="위험경계 (곳)")]
enc_ = dict(x=alt.X("예산:Q", title="예산 (억 원)", scale=alt.Scale(zero=False)),
            y=alt.Y("경사위험 방지:Q", title="경사위험 방지"))
base_c = alt.Chart(cvd).mark_line().encode(
    strokeDash=alt.StrokeDash("기준:N", scale=alt.Scale(domain=cdom, range=[cdash[k] for k in cdom]), legend=None),
    strokeWidth=alt.StrokeWidth("굵기:Q", scale=None, legend=None),
    color=alt.Color("기준:N", scale=alt.Scale(domain=cdom, range=crng), sort=cdom,
                    legend=alt.Legend(orient="top", title=None, columns=4, labelLimit=0, symbolType="stroke",
                                      symbolStrokeWidth=3)), **enc_)
hover_ = alt.Chart(cvd).mark_point(size=60, filled=True, opacity=0.001).encode(tooltip=tip_, **enc_)   # 점 위에 올리면 경계 수
dots_ = alt.Chart(cvd).mark_circle(size=16).encode(color=alt.Color("기준:N", scale=alt.Scale(domain=cdom, range=crng),
                                                                 legend=None), tooltip=tip_, **enc_)
rule = alt.Chart(pd.DataFrame({"예산": [cur["spent_won"] / 1e8]})).mark_rule(
    strokeDash=[4, 3], color="#8A93A3").encode(x="예산:Q")
pp = alt.Chart(pts).mark_point(filled=False, size=80, strokeWidth=2, color=INK).encode(
    tooltip=[alt.Tooltip("점:N", title="시나리오"), alt.Tooltip("경사위험 방지:Q", format=",.1f"),
             alt.Tooltip("위험경계:Q", title="위험경계 (곳)")], **{k: v for k, v in enc_.items()})
pt = alt.Chart(pts).mark_text(dy=-13, fontSize=12, fontWeight="bold", color=INK).encode(
    x="예산:Q", y="경사위험 방지:Q", text="점:N")
st.altair_chart((base_c + dots_ + hover_ + rule + pp + pt).properties(height=360), use_container_width=True)
_fig(8, "예산별 경사위험 방지 · 굵은 빨강: 제안 · 점 마우스 오버 시 위험경계 수 표시",
     info="점선: 단일 기준 선정(긴 점선 경사, 짧은 점선 통행량) · 실선: 위험×통행량(δ=0)\n"
          "제안: 예산마다 δ 하한(파레토 전환점)\n회색 세로 점선: 현행 투입액 · 빈 원: 현행 · S1(현행 예산 δ=4) · S2(예산 +30% δ=5)")

rows = [_row("현행 실제", cur), *_greedy_rows(float(B)),
        _grid_row("위험×통행량", r0, ctx), _grid_row(f"제안 δ = {dv:g}", r1, ctx)]
tb = pd.DataFrame(rows)
fmt1 = lambda v: "-" if v is None or pd.isna(v) else f"{v:,.1f}"  # noqa: E731
show = tb.assign(**{
    "평균경사": tb["평균경사"].map(lambda v: "-" if v is None or pd.isna(v) else f"{fv(v, U_PCT)}"),
    "평균통행": tb["평균통행"].map(fmt1),
    "경사위험 방지": tb["경사위험 방지"].map(fmt1),
    "위험경계": tb["위험경계"].map(lambda v: f"{int(v)}곳"),
    "하류 전이위험": tb["하류 전이위험"].map(fmt1),
})
st.dataframe(show, hide_index=True, use_container_width=True)
_tbl(2, f"예산 {fv(B/1e8, U_EOK)}, 선정 기준별 결과 (경사·통행량 기준은 값이 큰 순으로 예산까지 선정)")
tb["색"] = tb["선정 기준"].map(lambda s: next((k for k in PLAN_COLORS if s.startswith(k)), "제안"))
order = list(tb["선정 기준"])
colr = alt.Color("색:N", scale=alt.Scale(domain=list(PLAN_COLORS), range=list(PLAN_COLORS.values())), legend=None)
b = st.columns(2)
for col, f, fmt in zip(b, ["경사위험 방지", "위험경계"], [",.0f", "d"]):
    base = alt.Chart(tb).encode(y=alt.Y("선정 기준:N", sort=order, title=None,
                                        scale=alt.Scale(paddingInner=0.3, paddingOuter=0.15)),
                                x=alt.X(f"{f}:Q", title=f + ("" if f == "경사위험 방지" else " (곳)")),
                                color=colr)
    col.altair_chart((base.mark_bar(cornerRadiusEnd=4)
                      + base.mark_text(align="left", dx=5, fontSize=11).encode(color=alt.value(INK))
                      .encode(text=alt.Text(f"{f}:Q", format=fmt)))
                     .properties(height=190), use_container_width=True)
_fig(9, "선정 기준별 경사위험 방지(좌측)와 위험경계(우측)")

# ── 4. 민감도 분석 ───────────────────────────────────────────────────
st.header("7. 민감도 분석", help="δ 하한: 예산선별 파레토 전환점(Kneedle)  \nδ 상한: 편익 손실 5% 이내 최대 δ  \n"
                              "탐색 δ: 0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7, 10, 12 — 하한·상한은 이 격자값 중에서 결정되므로 "
                              "두 값이 같은 격자점에 놓이면 권장 범위가 한 값으로 표시됨  \n하류 전이위험은 하류 유동인구 기준(발표 표와 동일)")
lo, up = summ.at[B, "하한δ"], summ.at[B, "상한δ"]
lo, up = (None if pd.isna(lo) else float(lo)), (None if pd.isna(up) else float(up))
k4 = st.columns(4)
_gB = gdf[gdf["_B"] == B].sort_values("δ")
_nx = _gB[_gB["δ"] > (up if up is not None else -1)].head(1)          # 상한 바로 다음 δ — 5% 기준을 넘는 지점
_rng = "-" if lo is None or up is None else (f"{lo:g}" if lo == up else (f"{lo:g} ~ {up:g}" if lo < up else "범위 없음"))
_metric(k4[0], "권장 δ 범위", _rng,
        f"하한 {lo:g} (전환점) · 상한 {up:g} (손실 5% 이내)" if lo is not None and up is not None else None)
_metric(k4[1], "상한 초과 지점", "-" if _nx.empty else f"δ = {_nx['δ'].iloc[0]:g}",
        None if _nx.empty else f"편익 손실 {fv(_nx['편익손실%'].iloc[0], U_PCT)} (5% 초과)")
_metric(k4[2], f"편익 손실 (δ = {dv:g})", f"{fv(r1['편익손실%'], U_PCT)}", "δ = 0 대비")
_metric(k4[3], f"하류 전이위험 감소 (δ = {dv:g})", f"{fv(r1['감소%_하류통행'], U_PCT)}", "δ = 0 대비")
summ_df = R.grid_summary(gdf, "감소%_하류통행")
s = st.columns([1.35, 1])
with s[0]:
    st.altair_chart(V.heatmap(gdf, summ_df, "감소%_하류통행", sel=(B, dv), height=360), use_container_width=True)
with s[1]:
    st.altair_chart(V.band(summ_df, cur["spent_won"] / 1e8, height=360), use_container_width=True)
_fig(10, "좌측: 하류 전이위험 감소율(δ = 0 대비) · 테두리 = δ 하한 · 검은 점 = δ 상한 · 흐린 칸 = 편익 손실 5% 초과 · 흰 원 = 선택 · "
        "우측: 예산별 권장 δ 범위, 세로 점선 = 현행 투입액",
     info="δ 하한(진한 테두리): 예산별 파레토 전환점(Kneedle)\n"
          "δ 상한(검은 점): 편익 손실 5% 이내 최대 δ, 즉 흐린 칸 직전 칸\n"
          "테두리 안에 점이 있는 칸: 하한과 상한이 같은 격자점에 놓인 경우")

_scenario_section(8, live=("재배치", float(B), float(dv)))
_footer()
