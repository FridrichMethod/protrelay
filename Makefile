PYTHON ?= python3
ENV ?=
WHEEL ?=
.PHONY: check wheel
wheel:
	rm -rf build
	uv build --wheel --out-dir dist

check:
	@set -eu; wheel="$(WHEEL)"; \
	if test -z "$$wheel"; then $(MAKE) wheel; \
	  version=$$("$(PYTHON)" -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])'); \
	  wheel="dist/protrelay-$$version-py3-none-any.whl"; fi; \
	scratch=$$(mktemp -d "$${TMPDIR:-/tmp}/protrelay-check.XXXXXXXX"); \
	trap 'rm -rf "$$scratch"' EXIT; \
	env="$(ENV)"; test -n "$$env" || env="$$scratch/venv"; \
	test -x "$$env/bin/python" || uv venv --python "$(PYTHON)" "$$env"; \
	uv pip install --python "$$env/bin/python" --reinstall-package protrelay "$$wheel" pytest; \
	interpreter=$$(cd "$$env" && pwd -P)/bin/python; \
	cd "$$scratch"; "$$interpreter" -I -m pytest "$(CURDIR)/tests"
