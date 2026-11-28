"""진입점 — 열선 취약구역 확인 및 배치 시스템.

    streamlit run app.py

페이지
    views/visualize.py  시각화 (서울 전역 열선 현황 · 골목길 미끄러짐 위험 · 기대 미끄러짐)
    views/optimize.py   최적배치 (지역 데이터 점검 · 위험구간 · MILP 예산/δ 탐색)
    views/guide.py      설명 (README.md 렌더링 + GitHub 링크)
    views/demo.py       시연 (사이드바 '시연 모드'를 켜면 나타남 — 문제·해법·결과·민감도)
"""

import importlib
import os
import sys

import streamlit as st

TITLE = "열선 취약구역 확인 및 배치 시스템"

st.set_page_config(page_title=TITLE, layout="wide", initial_sidebar_state="collapsed")


def _reload_changed_utils() -> None:
    """배포 서버는 git push 뒤 페이지 파일만 다시 실행하고, 이미 불러온 utils 모듈은
    옛 버전을 그대로 쓴다(새 함수를 찾지 못해 AttributeError). 파일이 바뀐 utils 모듈이
    있으면 utils 전체를 다시 불러온다. 서로 참조하므로 두 번 돌려 옛 참조를 없앤다."""
    mods = {n: m for n, m in sys.modules.items()
            if (n == "utils" or n.startswith("utils.")) and getattr(m, "__file__", None)}
    changed = False
    for m in mods.values():
        try:
            mt = os.path.getmtime(m.__file__)
        except OSError:
            continue
        if getattr(m, "_src_mtime", mt) != mt:
            changed = True
        m._src_mtime = mt
    if changed:
        for _ in range(2):
            for n in sorted(mods):
                importlib.reload(sys.modules[n])
        for m in mods.values():
            m._src_mtime = os.path.getmtime(m.__file__)
        st.cache_resource.clear()   # 옛 클래스로 만든 객체(그래프·최적화 문맥) 폐기
        st.cache_data.clear()


_reload_changed_utils()

from utils import basemap as _bm  # noqa: E402  (재로드 뒤에 불러온다)

# 설정 — 시연/분석 전환과 배경 지도. 위젯 값은 key 로 세션에 남는다.
st.session_state.setdefault("demo_mode", os.environ.get("ROAD_APP_MODE", "demo").lower() != "analysis")
st.session_state.setdefault("basemap", _bm.OFFLINE if os.environ.get("ROAD_APP_BASEMAP", "").lower() == "offline"
                            else _bm.ONLINE)
with st.sidebar.expander("설정", expanded=False):
    st.toggle("시연 모드", key="demo_mode",
              help="켜면 시연 화면(대상 지역 · 현행 진단 · 최적 배치)만 보입니다. 끄면 분석 화면으로 바뀝니다.")
    st.radio("배경 지도", _bm.CHOICES, key="basemap",
             help="기본 지도는 인터넷에서 지도 타일을 받아 옵니다. 인터넷이 안 되면 '간단'을 고르세요.")
demo = st.session_state["demo_mode"]

if demo:
    # 시연은 한 화면만 — 페이지가 하나면 왼쪽 메뉴 목록이 숨는다. 설명(README)은 GitHub에서 본다.
    pages = [st.Page("views/demo.py", title="시연", url_path="demo", default=True)]
else:
    pages = [st.Page("views/visualize.py", title="시각화", url_path="visualize", default=True),
             st.Page("views/optimize.py", title="최적배치", url_path="optimize"),
             st.Page("views/guide.py", title="설명", url_path="guide")]
nav = st.navigation({TITLE: pages})
try:
    nav.run()
except Exception as exc:    # st.stop·st.rerun 은 BaseException 이라 여기 걸리지 않는다
    st.warning("이 화면에 필요한 자료가 없거나 아직 준비되지 않았습니다. "
               "'⓪ 대상 지역'에서 지역을 다시 고르거나 '자료 추가'로 자료를 받은 뒤 다시 열어 주세요.")
    if st.button("발표 대상지로 돌아가기"):
        for k in [k for k in st.session_state if str(k).startswith(("demo_region", "demo_gu", "demo_dongs_"))]:
            del st.session_state[k]
        st.session_state["demo_phase"] = "⓪ 대상 지역"
        st.rerun()
    with st.expander("오류 내용"):
        st.exception(exc)
