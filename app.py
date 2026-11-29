"""진입점 — 열선 취약구역 확인 및 배치 시스템.

    streamlit run app.py

화면은 views/demo.py 하나다 — ⓪ 대상 지역 → ① 현행 진단 → ② 최적 배치.
"""

import importlib
import os
import sys
from pathlib import Path

import streamlit as st

TITLE = "열선 취약구역 확인 및 배치 시스템"
PAGE_TITLE = "골목길 도로열선 최적 배치"
ABOUT = ("**골목길 도로열선 최적 배치** — 열선 융설수의 하류 위험전이를 고려한 보행자 중심 MILP 모형.  \n"
         "서울 성북구 정릉2동·정릉3동·성북동·돈암2동을 대상으로 현행 열선의 문제를 진단하고, "
         "예산과 전이위험 가중치에 따른 배치를 비교합니다.  \n"
         "제22회 한국대학생 산업공학 프로젝트 경진대회 · [GitHub](https://github.com/sqine/visualize-road)")

st.set_page_config(page_title=PAGE_TITLE, page_icon=str(Path(__file__).parent / "assets" / "favicon.png"),
                   layout="wide", initial_sidebar_state="collapsed",
                   menu_items={"About": ABOUT, "Get help": None, "Report a bug": None})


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

# 설정 — 배경 지도. 위젯 값은 key 로 세션에 남는다.
st.session_state.setdefault("basemap", _bm.OFFLINE if os.environ.get("ROAD_APP_BASEMAP", "").lower() == "offline"
                            else _bm.ONLINE)
with st.sidebar.expander("설정", expanded=False):
    st.radio("배경 지도", _bm.CHOICES, key="basemap",
             help="기본 지도는 인터넷에서 지도 타일을 받아 옵니다. 인터넷이 안 되면 '간단'을 고르세요.")

# 페이지가 하나면 왼쪽 메뉴 목록이 숨는다.
pages = [st.Page("views/demo.py", title=PAGE_TITLE, url_path="demo", default=True)]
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
