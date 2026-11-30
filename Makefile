PYTHON ?= python3
ENV ?= .venv
WHEEL ?=
.PHONY: check wheel
wheel:
	uv build --wheel --out-dir dist

check:
	@set -eu; wheel="$(WHEEL)"; \
	if test -z "$$wheel"; then $(MAKE) wheel; wheel="dist/protrelay-0.1.0-py3-none-any.whl"; fi; \
	test -x "$(ENV)/bin/python" || uv venv --python "$(PYTHON)" "$(ENV)"; \
	uv pip install --python "$(ENV)/bin/python" --reinstall-package protrelay "$$wheel" pytest; \
	"$(ENV)/bin/python" -I -m pytest tests
