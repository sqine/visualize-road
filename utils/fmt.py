"""수치 표시 규칙 — 단위별 소수점 자리와 붙이는 단위를 한곳에서 정한다.

    from utils.fmt import num, d3
    num(1.853e9 / 1e8, "억")   -> "18.53억"
    num(0.4142, "확률")         -> "0.414"
    d3("억")                    -> ",.2f"   (Altair 툴팁·텍스트 format 용)

자리수를 바꾸려면 UNITS 만 고치면 화면 전체가 따라 바뀐다.
"""
from __future__ import annotations

import math

# 종류: (소수 자리, 앞뒤 붙일 문자열, 천 단위 쉼표)
UNITS: dict[str, tuple[int, str, bool]] = {
    "억": (2, "{}억", True),            # 예산·비용 (억 원)
    "만원": (0, "{}만 원", True),        # 단가 (m당 만 원)
    "km": (2, "{} km", True),           # 연장
    "m": (0, "{} m", True),             # 짧은 길이·낙차·반경
    "낙차": (1, "{} m", True),           # 고도차
    "%": (1, "{}%", False),             # 비율·커버리지·경사도
    "%0": (0, "{}%", False),            # 순위 백분위처럼 정수로 충분한 비율
    "배": (1, "{}배", False),            # 배율
    "배2": (2, "{}배", False),           # 평균 비교처럼 차이가 작은 배율
    "건": (1, "{}", True),               # 기대 미끄러짐(낙상 확률 × 유동인구, 상대 지표라 단위 없음)
    "확률": (3, "{}", False),            # 낙상 확률 0~1
    "편익": (0, "{}", True),             # 경사위험 방지(합계 지표)
    "전이": (1, "{}", True),             # 하류 전이위험
    "유동": (1, "{}", True),             # 평균 유동인구
    "곳": (0, "{}곳", True),
    "구간": (0, "{}구간", True),
}


U_EOK, U_MANWON, U_KM, U_M, U_DROP = "억", "만원", "km", "m", "낙차"
U_PCT, U_PCT0, U_X, U_X2, U_CASE, U_PROB = "%", "%0", "배", "배2", "건", "확률"
U_BEN, U_EXP, U_FLOW = "편익", "전이", "유동"


def num(v, kind: str, dash: str = "-") -> str:
    """값 v 를 kind 규칙으로 문자열화. None·NaN 은 dash."""
    if v is None:
        return dash
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isnan(fv):
        return dash
    dec, tpl, comma = UNITS[kind]
    body = f"{fv:,.{dec}f}" if comma else f"{fv:.{dec}f}"
    return tpl.format(body)


def d3(kind: str) -> str:
    """Altair(d3-format) 용 서식 문자열 — 단위 글자는 붙지 않는다."""
    dec, _, comma = UNITS[kind]
    return f"{',' if comma else ''}.{dec}f"
