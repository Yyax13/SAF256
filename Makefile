.PHONY: all build

all: build

build:
	mkdir -p build
	g++ -O3 -march=native -std=c++20 x.cpp -o build/x -lm
