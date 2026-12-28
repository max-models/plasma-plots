# The scripts do not depend on each other: `make -j4 figures` runs four at a time.
FIGURE_SCRIPTS := api_index generate_docs_figures generate_desc_figures generate_coil_figures \
	generate_gvec_figures generate_real_example_figures generate_polar_figures generate_openpmd_figures

.PHONY: install test lint figures gallery showcase showcase_struphy showcase_codes docs-install docs-build docs-dev clean $(FIGURE_SCRIPTS)

install:
	uv sync --extra dev

test:
	uv run pytest

lint:
	uvx pre-commit run --all-files

# Renders docs/src/assets/figures/*.png (synthetic data, fast),
# docs/src/assets/figures/real_*.png (a real struphy simulation, needs the
# full compiled struphy runtime), gvec_*.png (real GVEC equilibria, needs
# uv pip install gvec) and desc_*.png (DESC's example equilibria, needs
# uv pip install desc-opt), coils_*.png (DESC's W7-X with coils in CoilStellaration's
# layout, needs desc-opt) -- see CONTRIBUTING.md. Not checked into git -- run this
# before building the docs site.
figures: $(FIGURE_SCRIPTS)

$(FIGURE_SCRIPTS):
	python3 scripts/$@.py

# Runs the scripts in examples/ that changed (FORCE=1 reruns all) for the Gallery pages;
# `starlight-gallery convert`, which writes the pages, runs as part of the docs build.
GALLERY := npx starlight-gallery execute $(if $(FORCE),--force,)

gallery:
	cd docs && DOCS_PYTHON=$(shell command -v python3) $(GALLERY)

# The runs of Struphy, GVEC, DESC and the other codes that open the front page
showcase: showcase_struphy showcase_codes

showcase_struphy:
	cd docs && for topic in struphy equilibria; do \
		DOCS_PYTHON=$(shell command -v python3) $(GALLERY) --source ../examples/showcase/$$topic || exit 1; \
	done

showcase_codes:
	[ -d docs/.cache/codes ] || uv venv --python 3.12 docs/.cache/codes
	UV_NO_SOURCES=true uv pip install --python docs/.cache/codes/bin/python -e ".[plotly]" pillow \
		-r examples/showcase/requirements.txt
	cd docs && for topic in beams fluids; do \
		DOCS_PYTHON=$(CURDIR)/docs/.cache/codes/bin/python $(GALLERY) --source ../examples/showcase/$$topic || exit 1; \
	done

docs-install:
	cd docs && npm ci

docs-build: figures showcase gallery
	cd docs && npm run build

# the link check runs in docs-build only (and in CI), not on every reload
docs-dev: figures showcase gallery
	cd docs && DOCS_VALIDATE_LINKS=false npm run dev

clean:
	rm -rf docs/dist docs/.astro docs/.cache docs/public/examples docs/src/content/docs/examples docs/src/assets/figures docs/public/figures docs/public/plotly docs/public/pyvista docs/public/llms-api.txt
	find . -name '__pycache__' -not -path './docs/node_modules/*' -exec rm -rf {} +
