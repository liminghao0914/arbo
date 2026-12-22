# Contributing

## Setup

```bash
pip install -e ".[dev]"
```

## Checks

Run these before opening a pull request. None needs a GPU or an API key.

```bash
ruff check .
pytest
```

The tests run whole searches against a scripted LLM and a toy backend. Those that start the agent's shell need Linux with bubblewrap and are skipped elsewhere.

## Secrets and paths

Do not add secrets, API keys, machine-local absolute paths, or private hostnames and IPs; CI greps the tree for these and fails on a hit. Keep credentials in `.env` (gitignored, documented in `.env.example`) and keep paths repository-relative.

## Third-party code

Code derived from another project keeps its license header and gets an entry in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Changing what the agent reads

The texts in `arbo/prompts/`, the tool descriptions in `arbo/agent/tools/` and the records in the observations decide what the agent sees, so a change to any of them changes the method. `tests/golden/first_request.json` pins the first request of a search, and the test that compares it fails on such a change.
