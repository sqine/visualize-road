# 내장 차트 라이브러리

전수 탐색 보고서(`data/sensitivity_grid.html`)가 인터넷 없이도 열리도록 Vega 계열 스크립트를 함께 둡니다. `utils/sensitivity_viz.py`의 `report_html`이 보고서를 만들 때 이 파일들을 HTML 안에 그대로 넣습니다. 파일이 없으면 CDN 주소를 그대로 씁니다.

| 파일 | 패키지 | 버전 | 라이선스 |
|---|---|---|---|
| `vega.min.js` | vega | 6.4.0 | BSD-3-Clause |
| `vega-lite.min.js` | vega-lite | 6.4.1 | BSD-3-Clause |
| `vega-embed.min.js` | vega-embed | 7.4.0 | BSD-3-Clause |

원문 라이선스는 `LICENSES.txt`에 있습니다. Altair 버전을 올려 Vega 주 버전이 바뀌면 같은 버전으로 다시 받아 둡니다(`npm pack vega@<버전>` 후 `build/*.min.js`).
