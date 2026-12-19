CXX      := g++
CXXFLAGS := -std=c++20 -O3 -march=native -DNDEBUG -Wall -Wextra -Wpedantic -Iinclude
TESTFLAGS := -std=c++20 -O2 -Wall -Wextra -Wpedantic -Iinclude
LDFLAGS  := -pthread

ifeq ($(OS),Windows_NT)
    EXE := .exe
    MKDIR_BUILD := if not exist build mkdir build
    RM_BUILD := if exist build rmdir /s /q build
else
    EXE :=
    MKDIR_BUILD := mkdir -p build
    RM_BUILD := rm -rf build
endif

.PHONY: all test bench replay clean

all: build/lob_tests$(EXE) build/lob_bench$(EXE) build/lob_replay$(EXE)

build/lob_tests$(EXE): tests/test_lob.cpp include/lob/*.hpp
	$(MKDIR_BUILD)
	$(CXX) $(TESTFLAGS) tests/test_lob.cpp $(LDFLAGS) -o $@

build/lob_bench$(EXE): src/bench.cpp include/lob/*.hpp
	$(MKDIR_BUILD)
	$(CXX) $(CXXFLAGS) src/bench.cpp $(LDFLAGS) -o $@

build/lob_replay$(EXE): src/replay_cli.cpp include/lob/*.hpp
	$(MKDIR_BUILD)
	$(CXX) $(CXXFLAGS) src/replay_cli.cpp $(LDFLAGS) -o $@

test: build/lob_tests$(EXE)
	./build/lob_tests$(EXE)

bench: build/lob_bench$(EXE)
	./build/lob_bench$(EXE)

clean:
	$(RM_BUILD)
