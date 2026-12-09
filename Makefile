# same-bits-two-stacks — entry points. See METHODOLOGY.md for the protocol.
.PHONY: test report quick full

# CPU-only unit tests (synthetic fixtures).
test:
	python3 -m unittest discover -s tests -v

# Regenerate RESULTS.md + results.csv from committed raw run records.
# Fails (non-zero) on schema violations or refused row pooling.
report:
	python3 harness/report.py --results results --out-md RESULTS.md --out-csv results.csv

# Tier B quick rerun: pre-registered subset (see scripts/quick.sh).
quick:
	scripts/quick.sh

# Full official run on the current machine (GPU required).
# Usage: make full STACK=cuda GPU=rtx3080
full:
	python3 harness/run_all.py --stack $(STACK) --gpu $(GPU)
