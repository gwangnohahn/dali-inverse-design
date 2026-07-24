# DALI 재제출 — 무결성 통합 점검 리포트

> 점검일: 2026-06-21 (코워크 세션) · 범위: `results/` 전체 데이터 + `code/` 전체 로직 ↔ 원고(DALI_Main_clean.docx) 대조
> 점검 방식: 축 A(데이터 재현) 자동 스크립트 + 축 B(코드-논리) 코드 정독·원고 대조
> 상세 데이터 점검: `results/analysis/integrity_report_data.md` 참조

## 0. 결론 요약

- **치명적 문제 없음.** 데이터·코드·원고 주장이 정직하게 일치한다.
- **축 A 데이터 무결성: 양호.** summary 통계 재현 693건 중 불일치 4건(전부 diffbbo의 보조 타이밍 값, 논문 미사용). p-value 재현 59건 전부 일치. 빈 파일·NaN·스키마·시드 불일치 0.
- **축 B 코드-논리 무결성: 양호.** 원고가 주장하는 방법론·수치가 실제 코드 구현과 일치하며, "졌다"는 결과(SFS Diff-BBO 열세, MOO hypervolume 열세, SFS/CCPP GA·TuRBO 우세)를 숨기지 않고 정직히 기재. DALI에 유리한 과장 미발견.
- **남은 일은 전부 편집/표기 수준**(데이터 재실행 불필요): SI 도판 번호 정합(사용자 수정 중), 하드웨어 표기, 공정성 caveat 한 문장, cosmetic 정리.

---

## 1. 축 A — 데이터 무결성 (raw ↔ summary 재현)

| 검사 | 결과 |
|---|---|
| CSV 1,053개 로드(궤적 860개) | 빈 파일·파싱실패·NaN/inf·중복행·시드불일치·비유한값 **전부 0** |
| summary 통계 재현(final best/AUC/std/n_seeds) 693건 | **689 일치 / 4 불일치** |
| p-value 재현(Mann-Whitney 양측·단측) 59건 | **전부 일치** |
| config 설정 일관성 16개 | 기준값 일치(편차 2건은 MOO 정당값 N_cand=1000, knn_k=2) |
| nHV(MOO) union 정규화 재현 | 일치 |

**불일치 4건(경미)**: `diffbbo_comparison/summary.json`의 `mean_cycle_time_sec`(steel) 4개. 원 실행 당시 다중프로세스 CPU 경합 상태의 실시간 wall-clock이라 재계산 시 미세 차이. **논문은 이 값을 쓰지 않음**(타이밍은 `timing_benchmark`로 대체 명시). 결과를 결정하는 모든 과학적 수치(final best·AUC·nHV·p-value)는 일치.

**오탐(정상 확인)**: NSGA-II 10세대(by-design), methane nHV>1(고정 정규화 시 발생 → union 정규화 도입 동기, 오류 아님).

---

## 2. 축 B — 코드-논리 무결성 (원고 주장 ↔ 코드 구현)

### 2.0 변수·목적함수 정의 + y/x 매핑 (역설계 핵심) — 직접 검증

> 역설계라 코드 명명이 **반대**(`dataset.x`=성능 y, `dataset.y`=조건 x)인 점이 가장 헷갈리는 부분이라 별도 정밀 검토.

**(1) 반대 명명의 일관성: 문제 없음.** `oracle`(조건→성능), `diffusion`(성능→조건), `verifier`(조건→성능), 정규화(`x_*`=성능 통계 / `y_*`=조건 통계), `clip`(조건을 조건 범위로), `objective_value`(성능 벡터에 적용) — 전 모듈이 이 관례를 일관되게 따름. 혼동으로 인한 축 바뀜 버그 없음.

**(2) 원본 제출본과 100% 동일(원본 보존 확인).** Energy & AI 제출본 코드(`DALI_code/exec_active_learning_*.py`)와 대조:
- `IDX_INPUT_VARS=[13,14,15,19,20,23,24,25]`(=성능), `IDX_OUTPUT_VARS=[16,17,18,21,22]`(=조건) → 재제출 `perf_idx`/`cond_idx`와 **동일**. 원본 주석·assert(`"Objective must use performance (y)"`)로 명시·방어됨.
- SO 방향 `[0,..,-1]`, MOO 방향 steel `[0,0,0,-1,-1,0,0,-1]` → 재제출과 **비트 단위 동일**.

**(3) 실제 데이터 컬럼 ↔ 인덱스 대조(목적함수 sanity).**

| 데이터셋 | 설계변수(조건 x) | SO 목적 | MOO 3목적 |
|---|---|---|---|
| SFS | C·Si·Mn·Ni·Cr (조성 5) | Fatigue↓ (원고 "negative fatigue objective" 명시) | P↓·S↓·Fatigue↓ |
| NOMC | R1/R2 Temperature·Flow (4) | C2 Yield↑ | C2 Yield↑·Coke yield↓·Hydrocarbon yield↑ |
| CCPP | 환경 4(온도·진공·기압·습도) | Electrical Power↑ | (SO 전용) |

SO 방향이 데이터 실측 범위와 일치(Fatigue 225–1190 min, C2 Yield 3–27 max, Power 420–496 max). NOMC MOO(C2↑·Coke↓·HC↑)는 화학적으로 합리적.

**판정: 변수·목적 설정과 y/x 매핑 모두 정합. 코드-차원 오류 없음.** 단, 아래 §3의 (5)(6)(7)은 "오류가 아닌 서술·정당화 보완 권장" 사항.

### 2.1 DALI 핵심 (직접 정독)

| 원고 주장 | 코드 | 판정 |
|---|---|---|
| verifier = FCNN 앙상블 5개, oracle(XGBoost)와 다른 계열, cond→perf | `V2.n_verifiers=5`, `FCNN(n_cond,n_perf)`, 평균=성능검증/분산=불확실성 | 일치 |
| adaptive π 60→90 선형(탐색→활용) | `adaptive_pi()` 선형, percentile cut tight↑ | 일치 |
| 성능필터 percentile + 다양성 batch B=5 | `np.percentile`, `greedy_select_v2` | 일치 |
| DALI(base) = kNN(k=5) + 고정 π=80 | `use_verifier=False` 경로 = kNN, 고정 π | 일치 |
| clipping = 물리범위 가드레일 | `np.clip(comp, data.min, data.max)` | 일치 |
| 설정: warm200·20cyc·B5·M8·α0.7·시드10·동일 oracle·동일 warm start | `COMMON`, `warm_start_indices`(전 방법 공유) | 일치(공정) |
| objective: steel은 −fatigue maximize | `direction=[...,-1]` → best 음수 정상 | 일치 |

### 2.2 Ablation·Clipping (subagent 검증)

- 컴포넌트 ablation (b)확산→유효범위 랜덤, (c)verifier선택 제거→랜덤B, (d)성능필터 제거: 코드 일치. (d)는 코드가 **개수 통제 후 랜덤 타깃**(더 엄밀)인데 본문은 "필터 제거"로 단순 표현(과소 서술).
- 인용 수치 완전 일치: NOMC 확산제거 27.26→26.19 p=0.0007 / CCPP 492.9→495.9 p=0.04 / 모듈 시너지 p=0.089("trend, 비유의"로 정직 표기).
- clipping: 마진(0/±10/±20/제거)만 바꾸고 파이프라인 동일 = "가드레일" 코드 근거. 성능 무관 summary로 성립. 잘린 비율 사이클별 기록 확인.

### 2.3 MOO·Baseline (subagent 검증)

- nHV union 정규화(`recompute_moo_union.py`): 전 방법 union으로 [0,1] box 공유 → nHV≤1. 수치 일치.
- MOO 품질 우위 **명시적 철회** 확인("make no claim of superior MOO quality"). 정직 3요소(|P| 최대·동일 프레임워크·bounded 비용) 코드로 뒷받침.
- Diff-BBO 재구현(UaE + CFG 확산 앙상블 + serial) 논문 충실, `implementation_notes.md` 상세. SFS 열세 p=0.028 정직 기재.
- 베이스라인 공정성: 동일 oracle·warm start·cycles·B·시드. SAASBO는 (축소 가능했으나) 10시드 완주. 누수·다른 oracle 없음.

---

## 3. 발견 이슈 및 권고 (심각도순)

**치명: 없음**

**주의 1건**
1. **SI 도판 번호 정합.** 현재 `DALI_SI_revised.docx` 캡션이 11개인데 번호가 S1–S9, S11, S12로 **S10 누락**. 또한 본문은 S3(ablation 설계) 삭제 + S4–S12→S3–S11 재넘버링 완료(코워크), SI는 사용자 직접 수정 중이라 현재 본문↔SI는 과도기 불일치. → 사용자 SI 수정(S1–S11 재번호화) 시 함께 해결. 수정 후 `manuscript/check_figs.py`로 정합 재검증 권장. (코드·데이터 문제 아님, 편집 cross-reference)

**경미(제출 전 권장)**
2. **하드웨어 표기.** 본문은 "RTX 4090 GPU 워크스테이션"을 명시하나 실험 스크립트는 전부 CPU 실행(`device=cpu`, 지침도 "CPU로 충분"). 계산시간 비교를 강조하는 논문이라, wall-clock이 어느 환경에서 측정됐는지 명확화(실제 실행 환경 확인 후 정정).
3. **GA 공정성 caveat.** GA surrogate가 oracle와 동일 XGBoost(model-match) 사실은 SI에 기재됨. 이를 "GA에 유리한 이점"으로 한 문장 명시하면 리뷰어 재지적 선제 차단.
4. **ablation (d) 명확화.** SI 방법에 "성능필터 제거 = 통과 개수 동일·타깃을 랜덤 선택" 한 줄 추가 권장(코드가 본문 표현보다 엄밀).
5. **데이터셋 변수·목적 정의 명시(재현성).** 원고에 SFS·NOMC의 설계변수 목록과 SO/MOO 목적이 본문에 명시 안 됨(CCPP 입력만 명시). SI에 데이터셋별 "설계변수 + SO 목적 + MOO 3목적" 표를 추가하면 재현성·정직성 인상 개선(리뷰어 재현성 지적 대응).
6. **SFS 변수 분류 근거.** 강철 조성 원소를 입력(C·Si·Mn·Ni·Cr)/출력(P·S·Cu·Mo)으로 나눠 oracle이 조성→조성+특성을 예측하고, MOO 목적에 P·S(통상 제어 입력)가 포함됨. **원본 제출본과 동일한 설정이라 일관성은 있으나** 화학적으로 특이 → 변수 선택 근거 한 줄(예: "이 5개를 설계 자유도로 고정") 권장.
7. **SFS fatigue 방향 동기.** 원 데이터셋(NIMS)은 fatigue strength(클수록 좋은 특성)인데 본 연구는 minimize. 벤치마크 목적이라 모든 방법 동일 방향 → 비교 무결성엔 무방하나, "왜 최소화 문제로 설정했는지" 동기 한 줄 있으면 리뷰어 의문 차단.

**경미(cosmetic, 결과 무영향)**
5. `diffbbo_comparison/summary.json`의 `config.seeds:[2,3]`는 마지막 CLI 인자 잔재(실제 10시드 완주). 정리 권장.
6. `diffbbo` `mean_cycle_time_sec` 4건 stale(§1, 논문 미사용).
7. `code/_tail.b64`·`__pycache__` 임시물 — GitHub 정리 단계에서 제거.

---

## 4. 다음 단계 (GitHub 게시 정리로 이관)

코드 경로 인자화 점검, `__pycache__`·임시물 제거, README/requirements 고정·LICENSE·.gitignore, 데이터셋 출처·라이선스 명시, REPRODUCE.md(실험별 재현 커맨드), raw 결과 공개 범위(=summary + 대표 run). 위 경미 5·6도 이 단계에서 함께 정리.
