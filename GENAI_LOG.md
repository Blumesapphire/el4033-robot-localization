# Generative AI usage log

Required for the report's GenAI declaration (missing declaration = 50% score reduction).
Add one row every time an AI tool helps with code, writing, figures, or analysis.

| Date | Member | Tool | Purpose | Files / sections affected |
|---|---|---|---|---|
| 2026-11-30 | Faiz (A1) | Claude (Anthropic) | Topic exploration, task decomposition, initial repository scaffold (shared models, data interface, mock data, dead-reckoning baseline, eval runner, stubs, tests) | `common/`, `eval/`, `tests/`, `configs/`, all stubs, `report/` template, `README.md`, `CONTRIBUTING.md` |
| 2026-12-03 | Faiz (A1) | Claude (Anthropic) | Drafted the simulator (waypoint + pure-pursuit trajectories, wheel-parameter mismatch, noise models, dropout) and its tests; reviewed and run by the author | `sim/generate.py`, `tests/test_generate.py`, `configs/base.yaml`, `configs/S5_generalization.yaml`, `README.md` |
| 2026-12-21 | Fajar (A2) | Claude (Anthropic) | Implemented obstacle geometry, occlusion, NLOS range bias and collision-free trajectories, with tests; Reviewed, ran the tests and generated S6–S7 locally | `sim/world.py`, `sim/generate.py`, `tests/test_world.py`, `configs/base.yaml`, `README.md` |
| 2026-12-21 | Afif (C) | ChatGPT (OpenAI) | Drafted a variable-landmark learned-gain KalmanNet adaptation, training and multi-seed/learning-curve runner, unit tests, and Methods draft; assisted pilot execution and interpretation | `kalmannet/`, `tests/test_kalmannet.py`, `report/sections/04_methods_dl.tex` |
| 2026-12-21 | Afif (C) | ChatGPT (OpenAI) | Consolidated example trajectory visualization into a parameterized script and updated reproduction instructions | `kalmannet/plot_example.py`, `kalmannet/README.md` |
| 2026-12-21 | Irfan (B) | Claude (Anthropic) | Drafted the EKF, UKF, chi-square gated variants, noise identification for EKF-tuned, NEES/NIS helpers and their tests, adapted to the shared interfaces | `classical/`, `tests/test_classical.py`, `eval/registry.py` |
| 2026-12-21 | Rafi (D) | Claude (Anthropic) | Extended the evaluation pipeline: Monte Carlo loop over S0–S7, multi-seed evaluation of learned estimators, ANEES with 95% chi-square bounds, runtime, CSV/LaTeX/npz outputs, PCRLB hook, tests; explained the dead-reckoning results. Reviewed and run by the author | `eval/metrics.py`, `eval/run_experiment.py`, `tests/test_eval.py` |
| 2026-12-23 | Faiz (A1) | Claude (Anthropic) | Environment-layout figure from the simulator, report layout and drafts of Sections II-A to II-C revised by the author, video slides and script, cross-check that found the missing update at k = 0 in KalmanNet, README update and removal of owner tags from code comments | `report/figures/fig1_env_layout.png`, report Sections II-A–II-C, video, `README.md`, code comments |
