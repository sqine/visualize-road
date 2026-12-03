# Optimal Placement of Heated Pavement in Alleys — Demo System

**English** | [한국어](README.ko.md)

> 🥉 **Bronze Prize, 22nd Korean University Students' Industrial Engineering Project Competition**
>
> **"Optimal Placement of Road Heating Cables in Alleys Considering Downstream Risk Transfer from Snowmelt Water — A Pedestrian-Centered MILP Model Applied to Seongbuk-gu, Seoul"** (demo web app)
>
> 박태훈 · 최주찬 · 윤준호 · 윤예리 · HAONING REN

**Live demo**: https://visualize-road-drjnb7ofsyd7bzuoyqxczn.streamlit.app/ (the interface is in Korean)

![Study area selection](docs/images/01_target.jpg)

## Contents

1. [Overview](#1-overview)
2. [Background and Problem](#2-background-and-problem)
3. [Demo Screens](#3-demo-screens)
4. [Methodology](#4-methodology)
5. [Key Results](#5-key-results)
6. [Data Processing and Error](#6-data-processing-and-error)
7. [Reconciliation with the Presentation](#7-reconciliation-with-the-presentation)
8. [Limitations and Future Work](#8-limitations-and-future-work)
9. [Running and Operations](#9-running-and-operations)
10. [Folder Structure](#10-folder-structure)

---

## 1. Overview

| Item | Description |
|---|---|
| Purpose | Demonstrate the data flow and results of the presentation on live screens |
| Problem | Place road heating cables while accounting for **downstream risk transfer**: water melted on a heated segment flows downhill and refreezes on the unheated segment below, moving pedestrian risk downstream |
| Study area | Jeongneung 2-dong, Jeongneung 3-dong, Seongbuk-dong and Donam 2-dong in Seongbuk-gu, Seoul (1,190 alley links, 847 candidate segments, 718 candidate boundary pairs) |
| Model | Budget-constrained MILP that maximizes prevented pedestrian slips and penalizes downstream boundary pairs |
| Flow | ⓪ Study area → ① Current diagnosis → ② Optimal placement (relocation / addition) |
| Stack | Streamlit single page, pydeck maps, Altair charts, pulp (CBC) MILP, sparse-matrix edge-current computation |

- The methodology and contributions are explained in the slides; the app is used to walk through the data and results.
- The earlier analysis screens (visualization, optimization, explanation pages) are kept on the `analysis-mode` branch.

## 2. Background and Problem

### 2.1 Current state of road heating in Seoul

- Falls among older adults concentrate in winter: 42.6% of fall patients aged 65+ are injured in winter (KDCA data).
- On an icy 5.56% slope, 41.4% of pedestrians slip; even on flat ice, 15.5% slip (WinterLab experiments, Dadkhah et al. 2026).
- Alleys and sidewalks are hard for snow-removal equipment to reach, so reactive measures (de-icers, manual labor) are limited. Heating cables are a preventive measure: surface sensors detect temperature and humidity and switch the system on automatically when snow falls.
- The number of heating installations in Seoul expanded about 8.8-fold over the last five years.
- Yet of the 1,395.6 km of at-risk alleys (slope ≥ 5.56%), only about 56 km (4.05%) are protected by heating.
- Installation costs about KRW 1.5 billion per 1.7 km (one 3 m lane), plus about KRW 40 million per year in electricity (Eunpyeong Citizen News, 2023). Budget limits rule out covering every risky segment, so prioritization is needed.

> At-risk alley: an alley with slope ≥ 5.56% (1/18), the maximum access-route gradient in Annex 1 of the Enforcement Rule of Korea's Act on Guarantee of Promotion of Convenience of Persons with Disabilities, the Aged and Pregnant Women, applied here as a pedestrian-risk threshold.

### 2.2 Prior work and our contribution

| Aspect | Prior research / administrative criteria | This study |
|---|---|---|
| Target | Arterial roads, vehicles | Alleys, pedestrians |
| Risk metric | Vehicle crash counts, traffic volume (AADT) | Expected pedestrian slips |
| Spatial unit | Individual segments | Segments plus interaction between adjacent segments (downstream risk transfer) |

- Prior icing-risk studies choose vulnerable segments from weather variables (temperature, snowfall, sunshine hours) and measure exposure by traffic volume. The Seoul Institute (2022-TR-07) selected 35 snow-removal-vulnerable administrative dongs, but at the dong level rather than road segments, and using resident population density rather than traffic.
- Designated icing-vulnerable sections are skewed about 4× toward arterial roads: arterials are 7% of Seoul's roads but 28.2% of designations.
- Refreezing countermeasures appear only in design guides (ASHRAE Handbook Ch.52) and construction standards (PPI technical notes); downstream and adjacent segments are not considered when choosing where to install (e.g., a reply at the Eunpyeong-gu council).

### 2.3 Downstream risk transfer

- Snowmelt from a heated segment flows downhill and refreezes on the unheated segment below. We call this **downstream risk transfer**.
- A **boundary pair** is a pair of adjacent alley segments where only the upstream segment is heated (both segments are alleys, midpoint elevation difference ≥ 2 m).
- Across Seoul there are 55,620 adjacent alley pairs with a drop of ≥ 2 m. Of the 2,079 pairs with heating upstream, 1,308 (62.9%) leave the downstream segment unheated.
- Citywide, downstream boundary alleys (1,194) are 1.80× steeper (7.18% vs 3.99%) and have a 1.54× higher mean slip probability (0.428 vs 0.278) than ordinary alleys (129,938).
- In the study area there are 70 heated/unheated boundaries; 51 have an elevation difference ≥ 2 m, and 17 of those are "heated above, unheated below" boundary pairs.

### 2.4 Study area selection

- **Seongbuk-gu** has the longest at-risk alley length of Seoul's 25 districts (138.8 km). It ranks first in installed heating, yet coverage relative to at-risk alleys is only 8.9%, ranking 19th (including arterial installations).
- **Weak administrative coverage**: designated icing sections capture only 26.7% of sloped alleys, below the random-designation expectation (44.4%).
- **Four dongs**: hillside neighborhoods on the slopes of Bukhansan and Bugaksan with a high share of at-risk alleys. They concentrate 41.7% of the district's at-risk alleys but only 21.4% of its icing designations (Jeongneung 2-dong has none).

### 2.5 Approach

- Choose heating locations by **expected slips** (slip probability × pedestrian volume) as the benefit.
- At the same time, penalize downstream boundary pairs to find placements that curb downstream risk transfer.
- Wind speed (cannot be collected per alley), temperature (little variation within a few km) and solar radiation (not significant in the analyses we reviewed) are excluded as selection factors.
- Results are presented as placements that maximize slope-risk prevention and curb downstream risk for the same budget, with alternatives across budgets and the risk-transfer weight δ.

## 3. Demo Screens

The step buttons at the top (⓪, ①, ②) follow the presentation. The next-step button at the bottom of each step scrolls back to the top. Hover over the ⓘ icon next to a figure or table to see its source, definition and criteria.

### 3.1 ⓪ Study area

- Select city → district → administrative dong. Dongs are multi-selected from a checkbox list; selecting none means the whole district.
- The default is the presentation study area (four dongs in Seongbuk-gu); data readiness is shown next to each step.
- The data list (current heating, slope, icing sections, pedestrian volume) shows availability and source links. Clicking a "needed" badge opens a pop-up with the required information and the agency to request it from.
- Analysis conditions (road type, time of day, age group) can currently be computed only for alleys, weekdays 06–11 h and all ages; other road types are placeholders for future data.

### 3.2 ① Current diagnosis

| Section | Content |
|---|---|
| 1. Current heating | Citywide map (Fig. 1) and study-area map (Fig. 2) side by side, four key indicators, slope and slip-probability distributions for downstream boundary vs. ordinary alleys (Fig. 3) |
| 2. Alley slopes | Length and heating share by slope class, slip probability by slope, at-risk alleys by dong |
| 3. Problem sites | Maps and street-view photo cards for unheated high-traffic segments, heated low-traffic segments and downstream boundary pairs |
| 4. If all at-risk alleys were heated | Coverage and prevented-slip curves for a unit-cost input and budget slider, plus installed length and annual electricity cost. Computed in the browser for instant response; a "current budget" button restores the default |

![Current heating](docs/images/02_diagnosis.jpg)

![Alley slopes](docs/images/03_slope.jpg)

![Problem sites](docs/images/04_problem.jpg)

![If all at-risk alleys were heated](docs/images/05_full_install.jpg)

- Map legends and notes are placed in ⓘ tooltips.
- On the study-area map, hovering over a downstream boundary point (navy circle) shows a site photo; clicking shows the photo with details (slope, slip probability, downstream pedestrian volume, expected slips).
- Amenity locations come from OpenStreetMap (`data/demo_poi.csv`, pharmacies excluded).

### 3.3 ② Optimal placement

Optimal placement is available only for the study area, where pedestrian volume is linked. There are two modes: relocation (default) and addition.

- The "＋ Add scenario" button next to the mode selector adds a user scenario for either mode. In the pop-up you choose the mode (relocation / addition), budget, δ and a name; the app then switches to that mode and shows the scenario in the comparison chart. "Clear all" inside the pop-up removes user scenarios.

#### (1) Relocation — presentation scenarios S1 and S2

- Current heating is removed from the candidates and the entire budget is reallocated. Each result is looked up from the budget × δ grid search (`data/sensitivity_grid.parquet`).
- Scenarios: S1 (budget frozen at KRW 1.853 billion, δ = 4) and S2 (budget +30%, KRW 2.410 billion, δ = 5).
- The δ = 0 placement and the proposed placement are shown side by side, with remaining and resolved boundary counts labeled on the same cluster circles.

![Relocation](docs/images/07_relocation.jpg)

- **Strategy comparison**: a scatter plot shows the top expected-slip segments missed by the slope criterion, the traffic criterion and risk × traffic (δ = 0), plus effect curves by budget and a results table by selection criterion.

![Strategy comparison](docs/images/08_strategy.jpg)

- **Sensitivity analysis**: a recommended-δ-range chart by budget and a budget × δ heatmap. See [4.4](#44-recommended-δ-range--pareto-knee-and-5-cap) for how to read them.

![Sensitivity analysis](docs/images/09_sensitivity.jpg)

#### (2) Addition — keep current heating

- With current heating fixed, choosing an additional budget and δ solves the MILP to select new segments.
- Six presets are provided: goal (benefit first / boundary reduction first) × size (small KRW 0.2 billion / medium 0.5 billion / large 1.853 billion). Selecting one sets the budget and δ sliders.

| Preset | Benefit first (keep boundaries ≤ current) | Boundary reduction first (minimize boundaries) |
|---|---|---|
| Small · +KRW 0.2 bn | δ 3 · boundaries 17 → 15 | δ 8 · boundaries 17 → 12 |
| Medium · +KRW 0.5 bn | δ 2 · boundaries 17 → 15 | δ 6 · boundaries 17 → 13 |
| Large · +KRW 1.853 bn | δ 4 · boundaries 17 → 14 | δ 8 · boundaries 17 → 12 |

- Added segments are grouped into up to five spatial clusters drawn as circles. Each label shows the boundary-pair count before and after; clusters where boundaries are resolved are drawn with a thick circle.
- Preset δ values were chosen by boundary count and follow a different rule from the 5% benefit-loss cap used for relocation.

![Addition](docs/images/06_addition.jpg)

#### (3) Scenario comparison

- Current, S1, S2, user scenarios and the current setting (teal point) are plotted on a plane of slope-risk prevention (x) × downstream transfer risk (y). Lower right is better.
- Equal-budget lines and the grid-search results are drawn in the background. In addition mode, the addition curve (solid, δ 0–8) and the relocation budget line for the same total budget (dashed) are drawn together to compare the two modes.
- Strip charts on the right compare each indicator (slope-risk prevention, risk boundaries, downstream transfer risk).

![Scenario comparison](docs/images/10_scenario.jpg)

## 4. Methodology

### 4.1 Parameters

| Symbol | Definition | Source |
|---|---|---|
| riskᵢ | Slip probability at segment slope θᵢ | Empirical distribution of the maximum achievable angle (MAA) from 58 WinterLab icy-slope walking sessions, P(MAA < θᵢ): 0.414 at 5.56%, 1.0 at ≥ 21.3% |
| flowᵢ | Pedestrian volume on the segment | Seoul's estimated pedestrian volume per 10 m road section (B030, Dec 2016), weekdays 06–11 h, summed per road link |
| riskᵢ·flowᵢ | Expected slips | Amount prevented if heated (benefit) |
| D | Candidate boundary pairs | Adjacent pairs where upstream i is ≥ 2 m higher than downstream j (718 pairs in the study area) |
| wᵢⱼ | Transfer weight | Boundary pedestrian flow (edge current) × downstream slip probability |
| δ | Risk-transfer weight | Penalty intensity (user-set, explored over 0–12) |
| COST_PER_M | Installation cost per meter | KRW 1.5 billion / 1,700 m ≈ KRW 882,000 |

- **MAA distribution**: at the Toronto Rehabilitation Institute's WinterLab, the slope of an icy ramp was raised 1° at a time to find the steepest slope a person could walk up and down without slipping. We read 58 of 74 sessions from the paper's figure and use them as a step-shaped empirical distribution.
- **Boundary flow (current-flow)**: the road network is treated as an electrical circuit with link conductance equal to the mean pedestrian volume at its two ends. Current equal to each node's pedestrian volume is injected, and the total current through a link is defined as its pedestrian flow (Newman's 2005 random-walk betweenness). A single sparse LU factorization of the Laplacian solves all sources in one batch.

### 4.2 Optimization model

```
max  Σᵢ riskᵢ·flowᵢ·xᵢ  −  δ · Σ_(i,j)∈D wᵢⱼ·bᵢⱼ
s.t. Σᵢ lengthᵢ · COST_PER_M · xᵢ ≤ B          (1) budget
     bᵢⱼ ≥ xᵢ − xⱼ        ∀(i,j) ∈ D          (2) boundary linearization
     xᵢ ∈ {0,1},  bᵢⱼ ∈ [0,1]
```

- **MILP structure**: installation xᵢ is binary (847 variables) and boundary bᵢⱼ is continuous (718 variables). Because bᵢⱼ has a negative coefficient in the objective, the optimum sets bᵢⱼ = max(0, xᵢ − xⱼ), which resolves to 0 or 1. Declaring bᵢⱼ continuous represents boundaries without adding integer variables.
- **No LP relaxation**: the budget constraint is a knapsack, so relaxing xᵢ to a continuous variable yields fractional solutions. At the study-area scale, CBC branch-and-bound finds the optimum in about one second.

### 4.3 Icing and the fixed point (MSA)

- **Icing**: unheated sloped candidate segments are assumed to be icy, and links adjoining them have their conductance multiplied by 0.75 (`A_RES` in `utils/milp.py`). This reflects pedestrians partly detouring around icy segments. The selected solution remains identical for values between 0.05 and 0.75.
- **Circular dependency**: placement determines which segments are icy, icing reroutes pedestrian flow and reshapes w, and w in turn determines the optimal placement. We therefore solve for a fixed point at which placement and flow are mutually consistent.
- **MSA (Method of Successive Averages)**: ① solve the MILP with w for the ice-free network → ② update icy segments from the solution and compute a new w → ③ blend w ← (1−λ)·w + λ·w_new with λ = 1/(k+2) → ④ stop when the selected set is the same twice in a row. Replacing w outright can make placements oscillate, so the update weight decays over iterations. This is the standard method for the route-choice/congestion loop in traffic assignment.
- The app caps iterations at 15 and records convergence and the iteration count for each result. Because the MILP is a 0/1 problem, convergence theorems for continuous MSA do not apply directly.

### 4.4 Recommended δ range — Pareto knee and 5% cap

- **Pareto optimality**: slope-risk prevention (benefit) and downstream risk reduction conflict. Sweeping δ from 0 to 12 traces the set of placements in which improving one metric requires conceding the other: the Pareto front.
- **Lower bound = knee (Kneedle)**: the δ of the point farthest from the chord joining the two ends of the benefit-loss % vs. transfer-risk-reduction % curve (Satopää et al. 2011). Below it, transfer-risk abatement available at little cost in benefit goes unused.
- **Upper bound = largest δ with ≤ 5% benefit loss**: the largest δ whose slope-risk prevention is no more than 5% below δ = 0. The 5% is a policy tolerance set by the authors so the cables' primary purpose, preventing slope risk, is not materially compromised; adjusting it shifts only the upper bound.
- **Rule**: if lower ≤ upper, the interval between them is the recommended range; if lower > upper, no δ satisfies both and the range is infeasible.

**Reading the sensitivity screen**

| Chart | Mark | Meaning |
|---|---|---|
| Recommended range | Red solid line / grey dashed line | δ lower bound (knee) / δ upper bound (5% benefit loss) |
| | Pink area | Recommended range (lower ≤ δ ≤ upper) |
| | Grey area | Infeasible (lower > upper): a budget band where the two criteria conflict, not a recommendation |
| | Vertical dotted line | Current budget |
| Heatmap (rows = budget, columns = δ) | Cell color | Downstream transfer-risk reduction (%) |
| | Thick-bordered cell | Lower bound (knee) |
| | Black dot | Upper bound (last δ within 5% loss) |
| | Faded cells | Benefit loss above 5% |
| | White circle | Current app setting |

- Within a heatmap row, if the bordered cell is at or left of the black dot, the cells between them are the recommended range; if the bordered cell is right of the dot (inside the faded area), the range is infeasible.

### 4.5 Evaluation metrics

| Metric | Definition | Better |
|---|---|---|
| Slope-risk prevention | Sum of expected slips on selected segments (Σ slip probability × pedestrian volume). Does not account for icing days, so it is a relative measure for comparing placements | Higher |
| Risk boundaries | Number of boundary pairs left after placement | Lower |
| Downstream transfer risk | Sum over remaining boundaries of downstream pedestrian volume × downstream slip probability (same basis as the presentation table) | Lower |

## 5. Key Results

### 5.1 Current diagnosis (study area)

| Indicator | Value |
|---|---|
| Share of heating left with unheated downstream (study area) | 51.5% (62.9% citywide) |
| At-risk alleys | 22.50 km |
| Heating coverage of at-risk alleys | 8.3% |
| Current slope-risk prevention | 233.7 |
| Downstream boundary vs. ordinary alleys | Mean slope 1.75×, mean slip probability 1.47× |

### 5.2 Comparison by selection criterion (budget KRW 1.853 bn = current budget, about 2,100 m of heating)

| Criterion | Segments | Slope-risk prevention | Risk boundaries | Downstream transfer risk |
|---|---:|---:|---:|---:|
| Current | 34 | 233.7 | 17 | 173.3 |
| Slope only | 79 | 1,156.3 | 57 | 236.3 |
| Traffic only | 52 | 2,328.9 | 6 | 90.0 |
| Risk × traffic (δ = 0) | 100 | 3,185.9 | 38 | 432.6 |
| **Proposed (δ = 4)** | **98** | **2,959.1** | **13** | **124.2** |

- The slope criterion favors steep, low-traffic segments and the traffic criterion favors gentle slopes; both miss the top expected-slip segments.
- Risk × traffic (δ = 0) yields the largest benefit but leaves 38 boundaries, producing the highest downstream transfer risk.
- The proposed placement concedes 7.1% of the δ = 0 benefit to resolve risk boundaries from 38 to 13 and abate downstream transfer risk by 71.3%.

### 5.3 Relocation scenarios

| Indicator | Current | S1 · budget frozen | S2 · budget +30% |
|---|---:|---:|---:|
| Budget | KRW 1.853 bn | KRW 1.853 bn | KRW 2.410 bn |
| δ | — | 4 | 5 |
| Segments | 34 | 98 | 112 (app: 110) |
| Slope-risk prevention | 233.7 | 2,959.1 | 3,160.6 (app: 3,170.7) |
| vs. current | 1× | 12.7× | 13.5× |
| Risk boundaries | 17 | 13 | 11 (app: 10) |
| Downstream transfer risk (vs. current) | — | −28% | −44% |

- With the same budget, the benefit reaches 12.7 times the current level; although the selected segments roughly triple, only 13 boundaries remain, down from 17.
- Prioritizing chokepoints where risk and traffic overlap puts about 4.6× more pedestrians on the same installed length.
- The 97 segments shared by both scenarios are the first priority; a 30% budget top-up selects 15 more.
- The abatement of downstream transfer risk depends on the baseline: −28% vs. current and −71.3% vs. the δ = 0 placement (S1).

### 5.4 Sensitivity

- On the app grid (22 budgets × 13 δ values), budgets of about KRW 0.9–2.2 billion (including the current 1.853 billion) have both bounds at δ = 2, so the recommendation is stable. At the current budget, δ = 3 already concedes 5.08% of benefit, exceeding the cap.
- Above about KRW 2.3 billion, the upper bound tightens to δ = 1.5 while the knee shifts out to δ = 3–5, so the range is infeasible. As heated segments expand, resolving boundaries requires continuous installation into low-benefit connecting segments.
- Below about KRW 0.9 billion, whether a single segment is included dictates the result, so outcomes vary irregularly across budgets.
- Presentation S1 (δ = 4) suppresses downstream risk more aggressively than the recommended range (7.1% benefit loss).

### 5.5 Addition (keep current heating)

- The medium preset (+KRW 0.5 billion, δ 2) selects 26 additional segments (0.56 km).
- Slope-risk prevention reaches 1,839, 7.9× the current level; two risk boundaries are resolved (17 → 15) and downstream transfer risk is abated by 36% (173.3 → 110.3).

## 6. Data Processing and Error

### 6.1 Pipeline

```
1:1,000 digital topographic map (2,489 sheets) → contours + spot heights → point cloud (lon, lat, elevation) → adaptive IDW → link-end elevations → slope → correction
TBGIS road links (180,460) → spatial match to OSM highway tags → alley / arterial / ambiguous / unclassified
Heating addresses ("start ~ end") → cleaning → VWorld geocoding → local shortest-path matching to links
B030 pedestrian volume → weekday · 06–11 h · age "all" → summed per link
WinterLab MAA, 58 sessions → empirical distribution P(MAA < θ)
→ seoul_links.parquet (citywide) · road_graph.json (four dongs, 1,190 links)
→ MILP candidates = alleys ∩ unheated (847 segments in the four dongs)
```

### 6.2 Slope — digital topographic map

- **Map sheets**: each 1:1,000 sheet is a tile of about 440 m × 500–555 m; Seoul is covered by 2,489 sheets (zip files containing ESRI Shapefiles, EPSG:5186).
- **Layers used**: contours (`N1L_F0010000`, attribute "contour value") and spot heights (`N1P_F0020000`, attribute "value") only. Both layers are 2D geometries with elevation recorded as an attribute value.
- **Point cloud**: spot heights are used as is; each contour vertex is tagged with its contour value and converted to a (lon, lat, elevation) point, and all 2,489 sheets are merged.
- **Interpolation**: grid-indexed adaptive IDW (inverse distance squared, 40 m radius) estimates elevations at both ends of each link; slope = |Δelevation| ÷ horizontal distance.
- **Coverage**: 99.6% of link midpoints (179,775 / 180,460) fall inside a map sheet; 96.8% of links have a slope value.

| Error item | Value | Note |
|---|---|---|
| Elevation error σ_z | 4.19 m | Contour-level hold-out cross-validation |
| Slope SE, short links (5–12 m) | ±48.2 pp | Larger for shorter links |
| Slope SE after correction | 17.72 → 4.47 pp | Monotone-path extension + inverse-variance shrinkage |
| vs. surveyed HD map | MAE 3.09 pp · RMSE 4.55 pp | 732 links, TIN-interpolated version |
| Solution retention after correction | 78.6% | Risk boundaries 13 → 10 |

- Individual link slopes carry large errors, so conclusions are drawn at the aggregate level and as comparisons between strategies.

### 6.3 Road type — OpenStreetMap

- TBGIS road links carry only a link ID and road code with no road class, so OSM `highway` tags are transplanted by spatial matching (`scripts/classify_road_type.py`).
- OSM roads are resampled to points about every 25 m; for each TBGIS link, up to five sample points take a majority vote of OSM classes within 30 m.

| Type | OSM highway tags | Links | Share | Length |
|---|---|---:|---:|---:|
| Alley | residential, living_street, unclassified | 139,943 | 77.5% | ≈ 6,379 km |
| Unclassified | no match within 30 m | 22,729 | 12.6% | ≈ 924 km |
| Arterial | primary, secondary, trunk, motorway, etc. | 12,360 | 6.8% | ≈ 1,243 km |
| Ambiguous | tertiary | 5,428 | 3.0% | ≈ 449 km |

- Only alleys are candidates; unclassified links are conservatively excluded. Pedestrian-only tags such as footway and steps do not belong to any group.

### 6.4 Heating — address geocoding

- The source data (993 records) has no coordinates, only "start ~ end" address strings and lengths.
- 1,590 cleaned addresses were geocoded with VWorld (1,436 succeeded, 90.3%), and start and end points were connected by local shortest paths to match road links.
- Of the 993 records, 375 matched as full paths, 281 matched at endpoints only and 337 failed; heating is marked on 2,294 links (116.8 km, vs. about 140 km reported).

### 6.5 Pedestrian volume · icing sections · slip probability

- **Pedestrian volume**: B030 is joined to TBGIS by link ID; only weekday (day code 1), 06–11 h (time codes 1 and 2) and age "all" rows are summed.
- **Icing sections**: the Ministry of the Interior and Safety's habitual icing sections are attached to links within 50 m.
- **Slip probability**: MAA values were read from Fig. 1 of Dadkhah et al. (2026) to build the empirical distribution (`utils/risk.py`).

| Step | Script |
|---|---|
| Map-sheet parsing, slope | `parse_citywide_chunk.py`, `finish_citywide_slope_v2.py`, `verify_tile_coverage.py` |
| Road-type classification | `classify_road_type.py` |
| Heating matching | `heating_address_split_v2.py`, `geocode_heating_citywide.py` |
| Dataset build | `build_seoul_dataset.py`, `build_link_geom.py`, `build_road_graph.py` |
| Model | `utils/risk.py` (slip probability), `utils/milp.py` (MILP, edge currents, MSA), `utils/region.py` (regional join, metrics, addition, grid search) |

### 6.6 Sources and terms of use

| Data | Provider | Source file | App file (`data/`) | Date |
|---|---|---|---|---|
| Road heating installations | Seoul Metropolitan Government Road Management Division · [Seoul Open Data Plaza OA-22584](https://data.seoul.go.kr/dataList/OA-22584/F/1/datasetView.do) | `자치구별 도로열선 설치현황_20260531.csv` | `heating_2026.csv` (original, 993 records) | 2026-05-31 |
| Heating address coordinates | MOLIT VWorld geocoding API | — | `heat` in `seoul_links.parquet` | 2026-09 |
| Icing-vulnerable sections | Ministry of the Interior and Safety · Public Data Portal (habitual icing sections) | `행정안전부_상습 결빙구간_20251107.csv` | `icing_zones.csv` (3,358 nationwide rows, Seoul only used) | 2025-11-07 |
| 1:1,000 digital topographic map | National Geographic Information Institute · Seoul · [NGII platform](https://map.ngii.go.kr) | 2,489 sheets | Derived slope and elevation only | 2024–2025 |
| Estimated pedestrian volume per 10 m section (B030) | Seoul · Seoul Big Data Campus (export approved) | `result(4개 행정동 발췌자료).csv` | `flpop.csv` | 2016-12 |
| Road links | Seoul · Seoul Big Data Campus (export approved) | `TBGIS_ROAD_LINK_FRM.shp` | `road_links.geojson` and derived files | 2016-05 |
| Road lines · road type | OpenStreetMap contributors · Overpass API | `seoul_roads_raw.geojson` | `seoul_roads.geojson`, `road_type` per link | 2026-05 |
| District boundaries | Statistics Korea census boundaries · [southkorea/seoul-maps](https://github.com/southkorea/seoul-maps) | `seoul_municipalities_geo_simple.json` | `seoul_gu.geojson` | 2013 |
| Dong boundaries | Ministry of the Interior and Safety · [vuski/admdongkor](https://github.com/vuski/admdongkor) | `HangJeongDong_ver20230701.geojson` | `seongbuk_dong.geojson`, `seodaemun_dong.geojson` | 2023-07-01 |
| MAA distribution | Dadkhah et al. (2026), *Applied Ergonomics* 131:104678 | Read from Fig. 1 | `utils/risk.py` | — |
| Amenities | OpenStreetMap contributors · Overpass API | — | `demo_poi.csv` (323 places) | 2026-11 |
| Street-view photos | Kakao Map Roadview screenshots (demo only) | — | `docs/demo_photos/*.jpg` | 2026-11 |
| Base map | CARTO · OpenStreetMap / Esri World Imagery | Live tiles | Not included | — |

- **Road heating installations**: Korea Open Government License Type 4 (attribution, non-commercial, no derivatives). The original is kept unmodified and only location data is joined, so we consider the no-derivatives condition respected. Used for non-commercial academic purposes with attribution.
- **B030 · TBGIS**: only aggregated data approved for export by the Big Data Campus is included.
- **Topographic map**: originals are not included, only derived slope and elevation. Credit: "NGII · Seoul 1:1,000 digital topographic map".
- **OpenStreetMap**: "© OpenStreetMap contributors" under the ODbL; the derived road-type classification is distributed under the same terms.

## 7. Reconciliation with the Presentation

Presentation figures were recomputed in code while building the app.

| Item | Presentation | App | Note |
|---|---|---|---|
| Downstream transfer risk | Defined by boundary flow; table values use downstream pedestrian volume | Both computed; table basis shown | Definition and computation differ |
| S1 (δ = 4) benefit loss | 7.1% | 7.1% | Exceeds the 5% cap; recommended δ at the current budget is 2 (lower = upper) |
| S2 (+30%, δ = 5) | 112 segments · 3,160.6 · 11 boundaries | 110 segments · 3,170.7 · 10 boundaries | MSA not converged at 8 iterations, converged at 10; app default is 15 |
| Slope-criterion greedy | 78 segments · 1,121.8 · 59 boundaries | 79 segments · 1,156.3 · 57 boundaries | Presentation approximated with 200 sources; app uses all sources |
| Sensitivity grid | 100 budgets × 100 δ (10,000 points) | 22 budgets × 13 δ | The app looks up a reduced grid for speed |
| Downstream boundary ratios | 1.80× · 1.54× | 1.75× · 1.47× | Presentation is citywide; app is the study area |
| Coverage (S1 · S2) | 7.1% / 8.0% | Not reproduced | Does not match candidate, alley or total length; definition to be confirmed |

## 8. Limitations and Future Work

| Area | Limitation | Effect | Next step |
|---|---|---|---|
| Validation | No records of actual fall locations | Accident reduction is not verified directly; results compare strategies within alley candidates | Winter field observation |
| Data age and accuracy | Slopes are interpolated from contours; pedestrian volume is from 2016 | Slope error and data age can affect rankings | 1 m DEM or field measurement, recent pedestrian data, actual construction costs |
| Icing probability | Equal icing conditions assumed for all segments | Priority differences from actual icing frequency are not captured | Combine temperature, solar radiation and surface condition into per-segment icing probability |
| Scope | Alley pedestrian risk only; OSM-unclassified links (12.6%) excluded | Hard to generalize to investment priorities for the whole network | Extend candidates to arterials, combine pedestrian and vehicle benefits |
| Existing winter maintenance | Effects of de-icers, labor and brine sprayers are not modeled | Benefit may be overstated where existing measures suffice | Incorporate unit cost and effect per measure to choose among heating, brine spraying and no treatment |
| Slip probability | 58 sessions read from a figure, 1° steps; participants averaged 30 years old and knew the surface was icy | Likely underestimates real risk | Combine data from older adults |
| Assumed values | Ice-avoidance factor 0.75 and 5% benefit-loss cap are set by the authors | 0.75: same solution over 0.05–0.75; 5%: moves the upper bound | Observe pedestrian avoidance, agree on a tolerance with the administration |

## 9. Running and Operations

### 9.1 Run

```bash
cd streamlit_app
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

- Requirements: Python 3.10–3.13, Streamlit 1.40 or later.
- `pulp` is pinned below 4.0. Version 4.x does not ship the CBC solver and declares variables differently, so the model does not run. Where CBC cannot run, addition falls back to an efficiency-ordered approximation and the screen says so.

### 9.2 Offline use

- All data needed by the app is in the repository; only base-map tiles need the internet.
- Offline, choose "Simple (no internet needed)" under Settings → Base map in the sidebar, or run as below. The base map shows district boundaries and names only, and the sensitivity chart library (Vega) is loaded from `viz/vendor/`.

```bash
ROAD_APP_BASEMAP=offline streamlit run app.py --browser.gatherUsageStats false
```

- Offline, the Kakao Roadview links in tooltips do not open.

**Running on a Windows PC without installation (USB)**

To run on a Windows PC without Python, a folder can be built that bundles a standalone Python and the packages.

```
golmok_demo_usb/
├─ 실행_run.bat      double-click → opens http://localhost:8501
├─ python/          Python 3.11 for Windows + packages (python-build-standalone)
└─ app/             copy of streamlit_app (without venv, .env, raw map sheets, archives)
```

```bash
# 1) Standalone Python for Windows
curl -L -o py.tar.gz https://github.com/astral-sh/python-build-standalone/releases/download/<release>/cpython-3.11.<x>+<release>-x86_64-pc-windows-msvc-install_only_stripped.tar.gz
tar xzf py.tar.gz                      # → python/
# 2) Windows wheels into python/Lib/site-packages
pip install --platform win_amd64 --python-version 3.11 --implementation cp --abi cp311 \
    --only-binary=:all: --target python/Lib/site-packages -r requirements.txt
```

- `실행_run.bat` sets `ROAD_APP_BASEMAP=offline` and runs `python\python.exe -m streamlit run app.py`. `app/.streamlit/config.toml` sets `headless = true` and `address = "localhost"` to skip the first-run e-mail prompt and the firewall warning.
- Running directly from USB is slow; copy the folder to the PC first.

### 9.3 Demo speed (result cache)

- 72 budget × δ combinations for addition, results by selection criterion and effect curves by budget are precomputed in `data/demo_cache/` and committed.
- Cached results are returned instantly; missing combinations are computed and saved.
- After changing data or the model, regenerate (about 30 seconds):

```bash
rm -rf data/demo_cache
DEMO_WARM=1 streamlit run app.py      # opening ② once computes and saves all combinations
```

### 9.4 Re-running the sensitivity analysis

- The 22 budgets × 13 δ grid search (`data/sensitivity_grid.parquet`, `.json`, `.html`) is committed; the app only reads it.
- To change conditions, run the script from `streamlit_app`. A standalone figure report (`sensitivity_grid.html`) is generated alongside.

```bash
python3 scripts/run_sensitivity_grid.py                         # presentation study area
python3 scripts/run_sensitivity_grid.py --budgets 60 --jobs 4   # larger grid on 4 processes
python3 scripts/run_sensitivity_grid.py --budget-range 5 50 --deltas 0,0.5,1,2,3,5,8,12
```

- The presentation's 100 × 100 grid (100 log-spaced budgets from 0.5% to 30% of KRW 35.17 billion × δ = 0 plus 99 log-spaced values from 0.02 to 12) reuses w per budget, bisects along the δ axis and runs on four processes.

### 9.5 API keys

- API keys are never written in code; they are read from environment variables only (`get_secret` in `utils/env.py`).
- The app itself needs no key. Only the heating re-geocoding scripts (`scripts/geocode_heating_*.py`) use a VWorld key.
- Set `export VWORLD_API_KEY=<your key>` or copy `.env.example` to `.env` and fill it in. `.env` and `.streamlit/secrets.toml` are excluded from commits.

### 9.6 Deployment

- Deployed on Streamlit Community Cloud (share.streamlit.io) from repository `sqine/visualize-road`, branch `main`, entry file `app.py`, Python 3.12.
- Pushing to `main` redeploys automatically. If the screen does not update, use Reboot in the app's management page.
- The link-preview image is captured automatically by Community Cloud once a day (it cannot be set in code and may take up to 24 hours to refresh).

## 10. Folder Structure

```
streamlit_app/
├── app.py                 entry point (settings, error guidance)
├── views/demo.py          demo screens (⓪ study area · ① current diagnosis · ② optimal placement)
├── utils/
│   ├── region.py          regional graph · join checks · metrics · addition · grid search · recommended δ range
│   ├── milp.py            MILP · edge currents · MSA
│   ├── risk.py            slip probability P(MAA<θ)
│   ├── fmt.py             number formatting rules
│   ├── foot_traffic.py    B030 pedestrian-volume reader
│   ├── sensitivity_viz.py grid-search figures (shared by app and scripts)
│   ├── basemap.py         offline base map
│   ├── data_bootstrap.py  data download/upload
│   └── env.py · geo.py · proj.py · data_loader.py · constants.py   for data-processing scripts
├── scripts/               data processing and placement experiments (grid search: run_sensitivity_grid.py)
├── viz/vendor/            chart libraries for offline use (Vega)
├── docs/
│   ├── images/            README screenshots
│   └── demo_photos/       street-view photos of problem sites
└── data/                  app data · demo_cache/ (result cache)
```

## References

**Literature**

1. Dadkhah, A. et al. (2026). *Applied Ergonomics*, 131, 104678. — 58 icy-ramp walking sessions (Toronto Rehabilitation Institute WinterLab), MAA distribution.
2. Newman, M. E. J. (2005). A measure of betweenness centrality based on random walks. *Social Networks*, 27(1), 39–54. — theoretical basis for current-flow edge currents.
3. Satopää, V. et al. (2011). Finding a "Kneedle" in a Haystack. *ICDCS Workshops*, 166–171. — Pareto knee detection.
4. The Seoul Institute (2022). *Selection of Snow-Removal-Vulnerable Areas* (2022-TR-07).
5. ASHRAE. *Handbook — HVAC Applications*, Ch.52 Snow Melting and Freeze Protection.
6. Plastics Pipe Institute (2024). Technical notes on snow-melting piping systems.
7. Enforcement Rule of the Act on Guarantee of Promotion of Convenience of Persons with Disabilities, the Aged and Pregnant Women, Annex 1 — access-route gradient 1/18 (5.56%).

**Data**

8. Seoul Metropolitan Government, *Road heating installations by district*, Seoul Open Data Plaza.
9. Seoul Metropolitan Government, *Estimated pedestrian volume per 10 m road section (B030)*, Dec 2016.
10. Ministry of the Interior and Safety, *Habitual icing sections*.
11. National Geographic Information Institute, 1:1,000 digital topographic map (Seoul).
12. Ministry of the Interior and Safety, administrative dong boundaries (July 2023).

**News and other**

13. Edaily (2025). KDCA data on the winter share of fall patients aged 65+.
14. Seoul Shinmun (2022). Report on snow-removal blind spots in alleys.
15. Eunpyeong Citizen News (2023). Report on heating installation and electricity costs.
16. Eunpyeong-gu Council minutes — reply on criteria for selecting heating sites.
