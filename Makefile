.PHONY: check lint format-check test ratchet

check: lint format-check test ratchet

lint:
	uv run ruff check .

format-check:
	uv run ruff format --check .

test:
	uv run pytest -q

ratchet:
	python3 scripts/agent_ratchet.py
