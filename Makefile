.PHONY: all reproduce verify
all:
	python3 tools/build.py
reproduce:
	python3 tools/reproduce.py
verify:
	python3 tools/verify_checksums.py
	python3 tools/check_mechanistic.py
