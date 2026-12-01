# Build:  make        Test:  make test        Clean:  make clean
# Mac: Homebrew gcc (Apple's gcc is clang, no OpenMP). Linux/CARC: gcc
ifeq ($(shell uname -s),Darwin)
  CC := gcc-16
else
  CC := gcc
endif
ifeq ($(shell uname -s),Darwin)
  MPICC := OMPI_CC=gcc-16 mpicc
else
  MPICC ?= mpicc
endif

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

ifeq ($(BLAS),accelerate)
  CFLAGS += -DKNN_USE_BLAS -DKNN_ACCELERATE
  LDLIBS += -framework Accelerate
endif

BIN    = bin
INC    = -Isrc
COMMON = src/common/vecio.c src/common/cli.c src/common/kernels.c
HDRS   = $(wildcard src/common/*.h)

TARGETS = $(BIN)/knn_serial $(BIN)/knn_omp $(BIN)/knn_mpi $(BIN)/knn_hybrid $(BIN)/test_topk

all: $(TARGETS)

$(BIN):
	mkdir -p $(BIN)

$(BIN)/knn_serial: src/knn_serial.c $(COMMON) $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) $(INC) -o $@ src/knn_serial.c $(COMMON) $(LDLIBS)

$(BIN)/knn_omp: src/knn_omp.c $(COMMON) $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) -fopenmp $(INC) -o $@ src/knn_omp.c $(COMMON) $(LDLIBS)

$(BIN)/test_topk: tests/test_topk.c src/common/topk.h | $(BIN)
	$(CC) $(CFLAGS) $(INC) -o $@ tests/test_topk.c

$(BIN)/knn_mpi: src/knn_mpi.c $(COMMON) $(HDRS) | $(BIN)
	$(MPICC) $(CFLAGS) $(INC) -o $@ src/knn_mpi.c $(COMMON) $(LDLIBS)

$(BIN)/knn_hybrid: src/knn_mpi.c $(COMMON) $(HDRS) | $(BIN)
	$(MPICC) $(CFLAGS) -fopenmp $(INC) -o $@ src/knn_mpi.c $(COMMON) $(LDLIBS)

# CUDA: build on a GPU node with `make cuda` (not part of `all`, since Mac/CI have no nvcc)
NVCC ?= nvcc
CUDA_ARCH ?= -arch=native
CUDA_OBJS = $(BIN)/cu_vecio.o $(BIN)/cu_cli.o $(BIN)/cu_kernels.o

cuda: $(BIN)/knn_cuda

$(BIN)/cu_%.o: src/common/%.c $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) $(INC) -c -o $@ $<

$(BIN)/knn_cuda: src/knn_cuda.cu $(CUDA_OBJS) $(HDRS)
	$(NVCC) -O3 $(CUDA_ARCH) $(INC) -o $@ src/knn_cuda.cu $(CUDA_OBJS) -lcublas $(LDLIBS)

test: all
	BLAS=$(BLAS) ./tests/run_tests.sh

clean:
	rm -rf $(BIN)

.PHONY: all test clean cuda