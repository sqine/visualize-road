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

demo = st.sidebar.toggle(
    "시연 모드", key="demo_mode",
    value=os.environ.get("ROAD_APP_MODE", "demo").lower() != "analysis",   # 기본은 시연 모드
    help="켜면 성북구 4개 동의 현행 진단과 최적 배치(전략별 비교·민감도 분석 포함)만 보여 줍니다. "
         "미리 계산한 결과를 쓰므로 조작하면 바로 바뀝니다. 끄면 분석 화면으로 돌아갑니다.",
)
st.sidebar.radio(
    "배경 지도", _bm.CHOICES, key="basemap",
    index=1 if os.environ.get("ROAD_APP_BASEMAP", "").lower() == "offline" else 0,
    help="기본 지도는 인터넷에서 지도 타일을 받아 옵니다. 인터넷이 안 되면 "
         "'간단'을 고르세요. 저장소의 자치구 경계와 이름만으로 배경을 그립니다.",
)

if demo:
    # 시연은 한 화면만 — 페이지가 하나면 왼쪽 메뉴 목록이 숨는다. 설명(README)은 GitHub에서 본다.
    pages = [st.Page("views/demo.py", title="시연", url_path="demo", default=True)]
else:
    pages = [st.Page("views/visualize.py", title="시각화", url_path="visualize", default=True),
             st.Page("views/optimize.py", title="최적배치", url_path="optimize"),
             st.Page("views/guide.py", title="설명", url_path="guide")]
nav = st.navigation({TITLE: pages})
nav.run()
