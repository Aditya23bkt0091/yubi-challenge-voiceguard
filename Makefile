# One-command entry points.  `make run` is the evaluation command.
IMAGE := voiceguard

.PHONY: run build test local local-test clean

run: build                       ## build + full end-to-end run (outputs in ./output)
	docker run --rm -v "$(CURDIR)/output:/app/output" $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build                      ## full automated test suite inside the container
	docker run --rm --entrypoint python $(IMAGE) -m pytest

local:                           ## run without Docker (Python 3.11+)
	PYTHONPATH=src python -m voiceguard run-all --out output

local-test:
	python -m pytest

clean:
	rm -rf output .pytest_cache .hypothesis
