"""배경 지도 — 인터넷 없이 그릴 수 있는 간단한 배경.

기본 배경(CARTO 지도 타일, Esri 위성)은 브라우저가 인터넷에서 타일을 받아 온다.
인터넷이 안 되는 환경에서는 그 자리가 비므로, 저장소의 자치구 경계(seoul_gu.geojson)로
연한 면·경계선·구 이름만 그린 배경을 대신 쓴다.

선택은 app.py 사이드바의 '배경 지도'(st.session_state["basemap"])가 정하고 두 페이지가 함께 쓴다.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pydeck as pdk

from .constants import DATA_DIR, GU_GEOJSON
from .geo import load_gu_geojson

OFFLINE = "간단 (인터넷 불필요)"
ONLINE = "기본 지도"
CHOICES = [ONLINE, OFFLINE]
_ROOT = Path(__file__).resolve().parent.parent
_NAME_KEYS = ("SIG_KOR_NM", "sig_kor_nm", "name", "자치구", "SGG_NM", "gu")


def is_offline(state) -> bool:
    return state.get("basemap") == OFFLINE


@lru_cache(maxsize=1)
def _gu_rows() -> tuple[list[dict], list[dict]]:
    gj = load_gu_geojson(_ROOT / DATA_DIR / GU_GEOJSON) or {}
    polys, labels = [], []
    for feat in gj.get("features", []):
        props = feat.get("properties", {})
        name = next((props[k] for k in _NAME_KEYS if isinstance(props.get(k), str)), "")
        g = feat.get("geometry") or {}
        rings = ([g["coordinates"]] if g.get("type") == "Polygon"
                 else g.get("coordinates", []) if g.get("type") == "MultiPolygon" else [])
        best = None
        for poly in rings:
            if not poly:
                continue
            outer = poly[0]
            polys.append({"polygon": outer, "name": name})
            if best is None or len(outer) > len(best):
                best = outer
        if best:
            lon = sum(p[0] for p in best) / len(best)
            lat = sum(p[1] for p in best) / len(best)
            labels.append({"name": name, "position": [lon, lat]})
    return polys, labels


def offline_layers(labels: bool = True) -> list[pdk.Layer]:
    """자치구 면·경계선(+이름). 다른 레이어보다 먼저(아래에) 넣는다."""
    polys, labs = _gu_rows()
    if not polys:
        return []
    out = [pdk.Layer(
        "PolygonLayer", polys, id="offline-gu",
        get_polygon="polygon", filled=True, stroked=True,
        get_fill_color=[238, 241, 245, 255], get_line_color=[150, 160, 176, 255],
        get_line_width=1, line_width_units='"pixels"', pickable=False,
    )]
    if labels:
        out.append(pdk.Layer(
            "TextLayer", labs, id="offline-gu-name",
            get_position="position", get_text="name",
            get_size=12, size_units='"pixels"', get_color=[110, 120, 136, 255],
            character_set='"auto"', font_family='"Apple SD Gothic Neo, Noto Sans KR, sans-serif"',
            pickable=False,
        ))
    return out
