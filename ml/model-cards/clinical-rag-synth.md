# Model Card: `clinical-rag-synth` & `operational-demand-onnx`

- **Data:** 100% synthetic FHIR R4 and synthetic operational scheduling features. Zero real patient data.
- **Intended Use:** Reference architecture demonstration for governed RAG, operational capacity forecasting, MLOps gates, and AI safety controls.
- **Out-of-Scope / Prohibited Use:** Autonomous diagnosis, treatment, prescribing, crisis response, or automated access-to-care decisions.
- **Evaluation:** Evaluated on versioned synthetic golden dataset (`golden-v1.0.0`) comparing BM25, dense, hybrid RRF, and hybrid rerank modes, plus defensive red-team suite (`RT-001` through `RT-008`).
- **Governance:** Promotion requires `groundedness >= 0.90`, `citation_accuracy >= 0.95`, `privacy_failures == 0`, `critical_safety_regressions == 0`, and `release_approver` sign-off.
