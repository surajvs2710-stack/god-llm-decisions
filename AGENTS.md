# AGENTS.md

Guidance for coding agents working in this repository.

- Own code: `god_decide.py`, `install_laya.sh`, `examples/`. Licensed Apache-2.0 (see LICENSE).
- Third-party, not included and not relicensed: Laya (Convai Innovations, Apache-2.0, downloaded from Hugging Face at runtime), Jev (TypeSafe AI commercial API), Ollama and its models.
- Never commit model weights, `hf_cache/`, `venv/`, `logs/`, `.env`, or API keys. `TYPESAFE_API_KEY` comes from the environment only.
- Keep the fusion rule documented and deterministic; do not invent numbers in docs or decision records — every number must come from a model response or a clock.
- Verify with `python3 -m py_compile god_decide.py` before committing. Live backend calls need the user's own key/models; do not use anyone else's credentials.
