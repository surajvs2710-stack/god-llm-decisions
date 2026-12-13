# Architecture

`god_decide.py` is a single-module engine with three layers:

1. **Backends** — `LayaBackend` (local CPU inference via the `laya` package; checkpoint downloaded from Hugging Face on first load) and the Jev backend (HTTPS to TypeSafe AI, key from `TYPESAFE_API_KEY`). Neither model is included in this repository.
2. **Fusion** — identical question wording to both backends; confidence-weighted average of probability distributions, renormalized (see README for the formula). Agreement yields the fused winner; `choice`/`score` disagreement escalates to a local Ollama adjudicator; `noul` disagreement is marked UNRESOLVED for human review. A one-backend verdict is refused unless `--allow-single` is passed.
3. **Decision records** — one append-only JSON record per decision in `logs/decisions.log` (git-ignored), carrying per-model distributions, confidences, latencies, model IDs, and timestamps. Records are plain JSON, not cryptographically signed.

Runtime artifacts (`hf_cache/`, `logs/`, `venv/`) are git-ignored and never published.
