# Build:  make        Test:  make test        Clean:  make clean
# Mac: Homebrew gcc (Apple's gcc is clang, no OpenMP). Linux/CARC: gcc
ifeq ($(shell uname -s),Darwin)
  CC := gcc-16
else
  CC := gcc
endif
MPICC ?= mpicc

# Apple Silicon uses -mcpu=native, x86 uses -march=native
ifeq ($(shell uname -m),arm64)
  ARCH := -mcpu=native
else
  ARCH := -march=native
endif

CFLAGS = -O3 $(ARCH) -std=gnu11 -Wall -Wextra
CFLAGS += -fopenmp-simd
LDLIBS = -lm

BLAS ?= 1
ifeq ($(BLAS),1)
  CFLAGS += -DKNN_USE_BLAS
  LDLIBS += -lopenblas
  ifeq ($(shell uname -s),Darwin)
    OPENBLAS := $(shell brew --prefix openblas)
    CFLAGS += -I$(OPENBLAS)/include
    LDLIBS += -L$(OPENBLAS)/lib
  endif
endif

BIN    = bin
INC    = -Isrc
COMMON = src/common/vecio.c src/common/cli.c src/common/kernels.c
HDRS   = $(wildcard src/common/*.h)

TARGETS = $(BIN)/knn_serial $(BIN)/knn_omp $(BIN)/test_topk

all: $(TARGETS)

$(BIN):
	mkdir -p $(BIN)

$(BIN)/knn_serial: src/knn_serial.c $(COMMON) $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) $(INC) -o $@ src/knn_serial.c $(COMMON) $(LDLIBS)

$(BIN)/knn_omp: src/knn_omp.c $(COMMON) $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) -fopenmp $(INC) -o $@ src/knn_omp.c $(COMMON) $(LDLIBS)

$(BIN)/test_topk: tests/test_topk.c src/common/topk.h | $(BIN)
	$(CC) $(CFLAGS) $(INC) -o $@ tests/test_topk.c

test: all
	BLAS=$(BLAS) ./tests/run_tests.sh

clean:
	rm -rf $(BIN)

.PHONY: all test clean