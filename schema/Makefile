PYTHON ?= python3

.PHONY: generate check parity test ui clean

generate:
	$(PYTHON) schema/generate.py

check:
	$(PYTHON) schema/generate.py --check

parity:
	$(PYTHON) -m schema.parity

test:
	$(PYTHON) -m pytest tests/test_p1_schema.py -q

ui:
	$(PYTHON) schema/ui/server.py --open

clean:
	rm -rf schema/generated/bin
