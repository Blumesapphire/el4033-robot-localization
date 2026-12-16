# Generative AI usage log

Required for the report's GenAI declaration (missing declaration = 50% score reduction).
Add one row every time an AI tool helps with code, writing, figures, or analysis.

| Date | Member | Tool | Purpose | Files / sections affected |
|---|---|---|---|---|
| 2026-11-30 | `<Faiz>` | Claude (Anthropic) | Topic exploration, task decomposition, initial repository scaffold (shared models, data interface, mock data, dead-reckoning baseline, eval runner, stubs, tests, LaTeX template, docs) | `common/`, `eval/`, `tests/`, `configs/`, all stubs, `report/` template, `README.md`, `CONTRIBUTING.md` |
| 2026-12-03 | Faiz (A1) | Claude (Anthropic) | Drafted the simulator (waypoint + pure-pursuit trajectories, wheel-parameter mismatch, noise models, dropout) and its tests; reviewed and run by the author | `sim/generate.py`, `tests/test_generate.py`, `configs/base.yaml`, `configs/S5_generalization.yaml`, `README.md` |
| 2026-12-16 | `<name>` (A2) | Claude (Anthropic) | Implemented obstacle geometry, occlusion, NLOS range bias and collision-free trajectories, with tests; `<reviewed and run by the author — edit when done>` | `sim/world.py`, `sim/generate.py`, `tests/test_world.py`, `configs/base.yaml`, `README.md` |
