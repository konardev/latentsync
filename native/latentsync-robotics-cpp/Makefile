CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native -ffast-math -Wall -Wextra

# On NVIDIA Jetson Orin AGX (ARM64), run: make CXXFLAGS="-O3 -std=c++17 -mcpu=native -ffast-math"
all: latentsync_edge_bench

latentsync_edge_bench: bench_and_verify.cpp latentsync_robotics.hpp
	$(CXX) $(CXXFLAGS) bench_and_verify.cpp -o latentsync_edge_bench

clean:
	rm -f latentsync_edge_bench latentsync_edge_bench.exe
