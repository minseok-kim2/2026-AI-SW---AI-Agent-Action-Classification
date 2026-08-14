# AI Agent Action Classification

2026 AI·SW중심대학 디지털 경진대회 AI 부문 참가 프로젝트입니다.

AI Agent의 현재 사용자 요청(`current_prompt`), 이전 상호작용 기록(`history`), 세션 및 작업공간 정보(`session_meta`)를 활용하여 다음에 수행할 Action을 예측하는 14-class 분류 모델을 개발했습니다.

## Team

- Team: 딸깍
- GitHub Organization: ddalkkak-ai

## Task

- Task: AI Agent Action Classification
- Classes: 14
- Evaluation Metric: Macro-F1
- Train Samples: 70,000
- Final Selected Model: v13
- Local OOF Macro-F1: 0.694455
- DACON Public Score: **0.6880367274**

## Project Overview

초기 데이터 분석과 TF-IDF 기반 모델링을 시작으로 사용자 요청뿐만 아니라 이전 Action, 실행 결과, 최근 사용자 발화, 세션 및 작업공간 정보를 단계적으로 활용했습니다.

이후 LinearSVC 기반 sparse modeling, multilingual E5 기반 semantic modeling, E5 fine-tuning, action transition 및 rule ensemble, template/retrieval memory, search specialist, router 구조 등을 실험하며 성능을 개선했습니다.

최종적으로 v13에서 기존 sparse/retrieval 구조와 E5-base 기반 multi-view search specialist 및 router를 결합하여 가장 높은 DACON 점수를 기록했습니다.

## Experiment Flow

1. Data Analysis & Baseline
2. TF-IDF / LinearSVC Sparse Modeling
3. Multi-field Feature Modeling
4. Search-action Specialist
5. Structured History & Action Transition
6. Multilingual E5 Ensemble
7. E5 Fine-tuning
8. Transition / Rule Ensemble
9. Template & Retrieval Memory
10. Multi-view Search Specialist & Router
11. Final Model Selection
12. Post-v13 Robustness & Alternative Modeling Experiments

## Model Development

초기 baseline에서는 `current_prompt`만 사용할 때보다 `history`와 `session_meta`를 함께 활용했을 때 Macro-F1이 개선되는 것을 확인했습니다.

이후 v1~v8에서는 sparse feature 확장, 구조화된 history, E5 semantic representation, transition/rule 정보 및 template memory를 단계적으로 결합했습니다.

v9~v13에서는 retrieval 및 multi-view search modeling과 router 구조를 발전시켰으며, v13에서 Local OOF Macro-F1 약 0.694455와 DACON Public Score 0.6880367274를 기록해 최종 모델로 선정했습니다.

v13 이후에는 session-safe Transformer, sparse/Transformer hybrid router, hard-example reweighting, nonlinear specialist, prototype/retrieval, hierarchical classification, LLM teacher, group classifier, meta router, retrieval recalibration 등을 추가 검증했습니다.

일부 실험에서는 validation 성능 상승 또는 특정 구조의 상보성을 확인했지만 fold/seed 안정성, 실제 DACON 성능, 데이터 누수 가능성, 실행 가능성 등을 종합적으로 고려하여 최종 모델은 v13으로 유지했습니다.

## Repository Structure

```text
ai-agent-action-classification/
├─ README.md
├─ .gitignore
├─ requirements.txt
│
├─ docs/
│  └─ experiment_summary.md
│
├─ notebooks/
│  ├─ 00_data_analysis.ipynb
│  ├─ 01_baseline_modeling.ipynb
│  ├─ ...
│  ├─ 13_v13_final_multiview_specialist.ipynb
│  ├─ ...
│  └─ 26_v28_retrieval_recalibration.ipynb
│
└─ submission/
   └─ script.py
```

## Final Model

최종 선정 모델은 **v13**입니다.

v13은 다음 요소를 결합합니다.

- structured prompt/history/session features
- TF-IDF / LinearSVC sparse modeling
- E5-base semantic representation
- multi-view search specialist
- retrieval-based information
- search-action specific routing

v13 validation에서는 기존 control 대비 Macro-F1이 개선되었으며, 실제 DACON 제출에서도 **0.6880367274**의 Public Score를 기록했습니다.

## Additional Experiments

v13 이후에도 다양한 개선 방향을 검증했습니다.

- session-safe mDeBERTa classification
- sparse + Transformer hybrid routing
- hard-example reweighting
- nonlinear MLP search specialist
- prototype and retrieval specialist
- hierarchical action classification
- role-aware dual-head Transformer
- external LLM teacher knowledge
- group-based classifier
- meta router
- retrieval gate recalibration

후속 실험은 단순 validation 최고점만을 기준으로 채택하지 않고, fold/seed 안정성, 데이터 누수 여부, 실제 DACON 성능 및 배포 가능성을 함께 검토했습니다.

## Repository Policy

대회 데이터 및 대용량 학습 산출물은 저장소에 포함하지 않습니다.

GitHub에 포함하지 않는 항목은 다음과 같습니다.

- competition dataset
- `final_model.joblib`
- submission ZIP files
- model checkpoints
- cache / artifacts
- generated submission CSV
- local virtual environment
- API keys or credentials

공개된 notebook은 프로젝트의 실험 과정과 모델 발전 흐름을 확인하기 위한 용도로 정리했습니다.

## Submission

최종 제출 inference 코드는 다음 위치에 있습니다.

```text
submission/script.py
```

평가 환경에서 필요한 패키지 관련 정보는 루트의 `requirements.txt`에 정리했습니다.
