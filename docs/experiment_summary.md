# Experiment Summary

## 1. Project Overview

본 프로젝트는 AI Agent의 현재 사용자 요청(`current_prompt`), 이전 상호작용 기록(`history`), 세션 및 작업공간 정보(`session_meta`)를 활용하여 다음에 수행할 Action을 예측하는 14-class 분류 문제를 다룹니다.

평가 지표는 Macro-F1이며, 학습 데이터는 총 70,000개 샘플로 구성되어 있습니다.

모델 개발 과정에서는 단순 TF-IDF 기반 baseline부터 시작하여 structured history, semantic embedding, E5 fine-tuning, transition/rule ensemble, retrieval, specialist, router 구조까지 단계적으로 확장했습니다.

최종적으로 **v13**을 최종 모델로 선정했으며 다음 성능을 기록했습니다.

- Local OOF Macro-F1: **0.694455**
- DACON Public Score: **0.6880367274**

---

## 2. Initial Data Analysis

초기 분석에서는 `current_prompt`만을 사용하는 경우보다 이전 상호작용 기록과 세션 정보를 함께 활용하는 것이 Action 예측에 유효한지 확인했습니다.

초기 TF-IDF + Logistic Regression 기반 실험 결과는 다음과 같습니다.

| Input | Macro-F1 |
|---|---:|
| current_prompt | 0.414530 |
| current_prompt + history | 0.519802 |
| current_prompt + history + session_meta | 0.535553 |
| + class balancing | 0.550685 |

이를 통해 현재 요청 텍스트만으로는 Action을 충분히 구분하기 어렵고, 이전 Action 및 실행 결과, 세션 상태 등 문맥 정보가 중요한 특징이라는 점을 확인했습니다.

특히 다음과 같은 search 관련 Action 간 혼동이 자주 발생했습니다.

- `read_file`
- `grep_search`
- `glob_pattern`
- `list_directory`
- `web_search`

이후 모델 개발에서는 해당 Action 그룹을 주요 개선 대상으로 설정했습니다.

---

## 3. Early Model Development

초기 모델은 sparse text representation을 기반으로 단계적으로 개선했습니다.

| Version | Main Change | Local Macro-F1 |
|---|---|---:|
| Baseline | TF-IDF + Logistic Regression | 0.550685 |
| v1 | Word/Char TF-IDF + LinearSVC | 0.557622 |
| v2 | Multi-field feature modeling | 0.597031 |
| v3 | Confusion-group specialists | 0.601721 |
| v4 | Structured history / transition features | 0.650014 |
| v5 | Sparse + multilingual E5 ensemble | 0.653943 |
| v6 | Fine-tuned E5 ensemble | 0.658835 |
| v7 | Transition / rule ensemble | 0.673077 |
| v8 | Template memory | 0.673188 |

### v1-v3: Sparse Modeling

초기 단계에서는 TF-IDF와 LinearSVC를 중심으로 모델을 구성했습니다.

단일 문자열로 모든 정보를 합치는 방식에서 벗어나 prompt, history, open files, metadata 등을 별도 feature space로 구성했으며, 혼동이 잦은 Action 그룹에 specialist classifier를 추가했습니다.

### v4: Structured History

v4에서는 단순 history text뿐만 아니라 다음과 같은 구조적 특징을 추가했습니다.

- last action
- previous action
- action sequence
- action arguments
- result summary
- success/failure state
- session / workspace metadata

이를 통해 Macro-F1이 약 0.60 수준에서 **0.650014**까지 상승했습니다.

### v5-v6: Semantic Modeling

v5부터 multilingual E5 기반 semantic representation을 sparse 모델과 결합했습니다.

v6에서는 E5 모델을 14-class Action classification 목적에 맞게 fine-tuning하여 의미 기반 표현력을 강화했습니다.

### v7-v8: Transition and Template Memory

v7에서는 이전 Action과 현재 요청 사이의 transition 및 rule 정보를 결합했습니다.

v8에서는 반복적으로 나타나는 prompt pattern을 활용하기 위해 template memory를 추가했으며 Local Macro-F1 **0.673188**을 기록했습니다.

---

## 4. Retrieval and Multi-view Modeling

v9 이후에는 기존 sparse/E5 구조를 유지하면서 retrieval 및 search-action specialist를 강화했습니다.

주요 발전 방향은 다음과 같습니다.

- contextual retrieval
- E5-base representation
- search-action specialist
- multi-view semantic features
- disagreement-based routing
- confidence / threshold routing

주요 실험 결과는 다음과 같습니다.

| Version | Result |
|---|---:|
| v8 DACON | 0.6732369361 |
| v9 Local | 0.675059 |
| v9 DACON | 0.6751395488 |
| v11 Local | 0.685450 |
| v11 DACON | 약 0.67986 |
| v12 DACON | 약 0.68644 |
| v13 Local OOF | **0.694455** |
| v13 DACON | **0.6880367274** |

---

## 5. Final Model: v13

최종 선정 모델은 **v13**입니다.

v13에서는 기존 모델의 강점을 유지하면서 search Action에 특화된 multi-view specialist를 추가했습니다.

주요 구성 요소는 다음과 같습니다.

- structured prompt/history/session features
- TF-IDF / LinearSVC sparse model
- E5-base semantic representation
- retrieval information
- multi-view search specialist
- search-action specific router
- confidence / margin based decision logic

v13 검증에서는 다음 결과를 기록했습니다.

- v12 control Macro-F1: **0.691796**
- v13 OOF Macro-F1: **0.694455**
- Gain: **+0.002659**
- Stable improvement: **True**

최종 DACON Public Score는 **0.6880367274**입니다.

---

## 6. Post-v13 Experiments

v13 이후에도 추가적인 성능 향상을 위해 여러 방향을 검증했습니다.

다만 후속 실험에서는 validation 최고점만을 기준으로 모델을 채택하지 않고 다음 조건을 함께 확인했습니다.

- fold stability
- seed stability
- data leakage
- changed prediction count
- actual DACON score
- inference feasibility
- deployment constraints

### v14: Second-pass Routing

v14에서는 threshold/router를 추가 조정하여 Local Macro-F1이 약 **0.695052**까지 상승했습니다.

그러나 실제 DACON Score는 **0.6810855871**로 v13보다 하락했습니다.

소수의 prediction만 변경하는 threshold tuning이 local validation에 과적합될 수 있음을 확인했으며 해당 모델은 폐기했습니다.

### v15: Future-history Recovery

v15에서는 동일 session의 이후 history를 활용하여 이전 Action을 복원하는 실험을 진행했습니다.

Random validation에서는 Macro-F1이 약 **0.845823**까지 상승했지만, 분석 결과 미래 정보가 validation prediction에 포함되는 data leakage가 존재했습니다.

따라서 해당 실험은 최종 모델 후보에서 제외했습니다.

### v16-v17: Session-safe Transformer and Hybrid Router

기존 random split에서 발생할 수 있는 session overlap 영향을 확인하기 위해 session-safe validation을 도입했습니다.

mDeBERTa 기반 모델의 성능은 다음과 같았습니다.

- Sparse control: 0.524646
- mDeBERTa epoch 2: 0.595488
- mDeBERTa epoch 3: 0.611229

v17에서는 sparse 모델과 mDeBERTa 모델의 disagreement를 이용한 OOF router를 검증했습니다.

- mDeBERTa: 0.611229
- Sparse: 0.524646
- OOF Router: 0.637883
- Oracle union: 0.726661

두 모델의 상보성은 확인했지만, 실제 DACON에서는 v13 성능을 넘지 못했습니다.

### v18: Hard-example Reweighting

검색 계열의 반복 오분류 샘플에 가중치를 부여했습니다.

- v13 reference: 0.694455
- v18 mean: 0.694495
- Mean gain: +0.000039
- Positive folds: 6 / 15

평균 성능은 소폭 상승했지만 fold 안정성이 부족하여 최종 후보에서 제외했습니다.

### v19-v22: Nonlinear Specialist and Retrieval

검색 Action에 대해 다음 방향을 검증했습니다.

- MLP specialist
- class-gated specialist
- prototype-based classification
- Top-k retrieval specialist

일부 seed 또는 fold에서는 개선이 나타났으나 반복 검증에서 안정적인 상승이 확인되지 않았습니다.

### v23-v24: Hierarchical / Role-aware Modeling

Action을 상위 group과 개별 Action으로 분리하는 hierarchical 접근과 dual-head Transformer를 검증했습니다.

v24 계열에서는 group classification 성능은 높은 수준을 기록했으나 최종 Action classification 성능은 v13보다 낮았습니다.

### v25: External LLM Teacher

외부 LLM을 이용해 Action별 knowledge pack을 생성하고 이를 offline inference model에 활용하는 구조를 설계했습니다.

최종 fixed notebook에서는 teacher response를 별도로 주입할 수 있도록 pipeline을 구성했지만, 실제 teacher response 기반 Stage A/B 실험은 수행하지 않았습니다.

따라서 해당 버전에는 비교 가능한 최종 Macro-F1이 존재하지 않습니다.

### v26-v27: Group Classifier and Meta Router

추가적인 group classifier와 meta routing 전략을 검증했으나 v13 대비 안정적인 개선을 확인하지 못했습니다.

### v28: Retrieval Recalibration

v13의 retrieval gate를 재조정하는 실험을 설계했습니다.

그러나 v13 validation cache에 필요한 exact row-level retrieval arrays가 존재하지 않아 동일 조건을 재현할 수 없었습니다.

임의의 대체 score를 사용하지 않고 실험을 중단했으며, 따라서 v28은 성능 하락 실험이 아니라 **실행 불가능성으로 종료된 검증 실험**으로 분류했습니다.

---

## 7. Final Selection Strategy

최종 모델 선정에서는 단순히 가장 높은 local validation score를 선택하지 않았습니다.

특히 v14와 v15 실험을 통해 다음 위험을 확인했습니다.

1. 작은 validation gain은 실제 test 성능으로 이어지지 않을 수 있음
2. threshold/router는 validation set에 과적합될 수 있음
3. session 구조를 잘못 활용하면 data leakage가 발생할 수 있음
4. 특정 fold 또는 seed에서만 나타나는 상승은 안정적인 개선으로 보기 어려움

따라서 Local OOF 성능, fold 안정성, 실제 DACON Score, inference feasibility를 함께 고려했고 최종적으로 **v13**을 제출 모델로 유지했습니다.

---

## 8. Final Result

최종 결과는 다음과 같습니다.

| Item | Result |
|---|---:|
| Final Model | **v13** |
| Local OOF Macro-F1 | **0.694455** |
| DACON Public Score | **0.6880367274** |
| Number of Classes | 14 |
| Train Samples | 70,000 |

v13 이후 다양한 alternative modeling 방향을 검증했지만 기존 최고 모델을 안정적으로 넘어서는 결과는 확인하지 못했습니다.

따라서 v13을 프로젝트의 최종 모델로 선정했습니다.

---

## 9. Repository Policy

대회 데이터 및 대용량 산출물은 GitHub에 포함하지 않습니다.

제외 항목:

- competition datasets
- trained model binaries
- `final_model.joblib`
- submission ZIP files
- checkpoints
- cache
- artifacts
- generated submission CSV
- virtual environment
- API keys / credentials

공개 notebook은 실험 과정과 모델 발전 흐름을 확인할 수 있도록 정리했으며, 출력 결과 및 실행 환경 관련 metadata는 공개용 파일에서 제거했습니다.

최종 inference 코드는 다음 경로에 포함되어 있습니다.

`submission/script.py`

평가 환경 관련 패키지 정보는 루트의 `requirements.txt`를 참고합니다.
