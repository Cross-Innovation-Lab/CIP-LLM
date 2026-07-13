# LLM experiment

Parallel LLM testing code and data for CIP-LLM.

## Contents

```
llm-experiment/
├── code/                 # Python package (persona, experiment, analysis)
├── scripts/              # Shell runners + localLLM launchers
├── data/persona/         # 1000 shared persona dossiers (JSON)
├── results/
│   └── standard_30trial_1000_v2_heartpred/
│       ├── config/run_config.json
│       └── parsed/{gemma,glm,qwen}/*.csv
└── requirements.txt
```

## Models

| Key   | Model            | Default port |
|-------|------------------|--------------|
| gemma | Gemma-3-27B-IT   | 8001         |
| glm   | GLM-4-32B-0414   | 8002         |
| qwen  | Qwen3-32B-AWQ    | 8003         |

All three expose an OpenAI-compatible endpoint at `/v1/chat/completions`.

## Released batch (`standard_30trial_1000_v2_heartpred`)

- Switch condition: `30-trial` (90 trials / session)
- Prompt strategy: `task_only`
- Persona prompt profile: `compact_enhance`
- Heart-speedup prediction: enabled
- Decoding: `temperature=0.7`, `top_p=0.9`
- Files: trial-level **parsed CSV only** (raw chat logs not included)

## Quick start

Run commands from this directory (`llm-experiment/`):

```bash
# 1) Python deps
pip install -r requirements.txt

# 2) Edit local model paths
#    scripts/localLLM/config/*.env  → set VLLM_MODEL_PATH

# 3) Start one server (example: Gemma)
bash scripts/localLLM/gemma.sh

# 4) Smoke test (1 session)
bash scripts/run_smoke.sh

# 5) Small pilot (default 5 sessions)
bash scripts/run_pilot.sh 5 30-trial gemma
```

### Useful scripts

| Script | Purpose |
|--------|---------|
| `scripts/run_smoke.sh` | End-to-end single-session check |
| `scripts/run_pilot.sh` | Small multi-session pilot |
| `scripts/run_main.sh` | Multi-model × switch-condition grid |
| `scripts/run_full_sequential.sh` | Full batch runner (used for the 1000-N release) |
| `scripts/gen_personas.sh` | Generate additional personas |
| `scripts/verify_persona_pool.sh` | Check persona pool integrity |
| `scripts/localLLM/{gemma,glm,qwen}.sh` | Start vLLM servers |
