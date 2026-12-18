CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic

all: build/cachesim

build/cachesim: src/main.cpp src/common.hpp src/policies.hpp src/learned.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ src/main.cpp

test: build/cachesim
	python3 tests/test_policies.py
	python3 tests/test_parity.py

bench: build/cachesim
	bash scripts/run_all.sh

clean:
	rm -rf build

.PHONY: all test bench clean
