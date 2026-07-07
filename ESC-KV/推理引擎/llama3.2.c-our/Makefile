# choose your compiler, e.g. gcc/clang
# example override to clang: make run CC=clang
CC = gcc

# SemanticKV / KV-cache strategy sources (linked into runq)
KV_SRCS = kv_cache_manager.c semantic_kv_manager.c semantic_kv_manager_optimized.c
KV_HDRS = kv_cache_manager.h semantic_kv_manager.h rvv_memops.h

# OpenMP + (optional) RVV build flags.
# Override examples:
#   make runomp RUNOMP_MARCH=-march=rv64gcv RUNOMP_DEFINES=-DUSE_RVV
#   make runomp RUNOMP_MARCH=-march=native
UNAME_M ?= $(shell uname -m 2>/dev/null)
RUNOMP_MARCH ?= -march=native
RUNOMP_DEFINES ?=
ifneq (,$(findstring riscv,$(UNAME_M)))
RUNOMP_MARCH ?= -march=rv64gcv
RUNOMP_DEFINES ?= -DUSE_RVV
endif
RUNOMP_CFLAGS ?= -O3 $(RUNOMP_DEFINES) $(RUNOMP_MARCH) -funroll-loops -finline-functions -ffast-math -ftree-vectorize -fopenmp -Wall -Wextra

# the most basic way of building that is most likely to work on most systems
.PHONY: run
run: run.c runq.c $(KV_SRCS) $(KV_HDRS)
	$(CC) -O3 -o run run.c -lm -lpcre 
	$(CC) -O3 -o runq runq.c $(KV_SRCS) -lm -lpcre

# useful for a debug build, can then e.g. analyze with valgrind, example:
# $ valgrind --leak-check=full ./run out/model.bin -n 3
rundebug: run.c runq.c $(KV_SRCS) $(KV_HDRS)
	$(CC) -g -o run run.c -lm -lpcre
	$(CC) -g -o runq runq.c $(KV_SRCS) -lm -lpcre

# https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html
# https://simonbyrne.github.io/notes/fastmath/
# -Ofast enables all -O3 optimizations.
# Disregards strict standards compliance.
# It also enables optimizations that are not valid for all standard-compliant programs.
# It turns on -ffast-math, -fallow-store-data-races and the Fortran-specific
# -fstack-arrays, unless -fmax-stack-var-size is specified, and -fno-protect-parens.
# It turns off -fsemantic-interposition.
# In our specific application this is *probably* okay to use
.PHONY: runfast
runfast: run.c runq.c $(KV_SRCS) $(KV_HDRS)
	$(CC) -Ofast -o run run.c -lm -lpcre
	$(CC) -Ofast -o runq runq.c $(KV_SRCS) -lm -lpcre

# additionally compiles with OpenMP, allowing multithreaded runs
# make sure to also enable multiple threads when running, e.g.:
# OMP_NUM_THREADS=4 ./run out/model.bin
.PHONY: runomp
runomp: run.c runq.c kv_cache_manager.c semantic_kv_manager.c semantic_kv_manager_optimized.c
	$(CC) -O3 -DUSE_RVV -fopenmp -ftree-vectorize -march=rv64gcv run.c  -lpcre -lm  -o run
	@echo "Building ultra-optimized runq with SemanticKV..."
	$(CC) -O3 -DUSE_RVV -march=rv64gcv -funroll-loops -finline-functions \
		-ffast-math -ftree-vectorize -fopenmp -lpcre -Wall -Wextra \
		-c kv_cache_manager.c -o kv_cache_manager.o
	$(CC) -O3 -DUSE_RVV -march=rv64gcv -funroll-loops -finline-functions \
		-ffast-math -ftree-vectorize -fopenmp -lpcre -Wall -Wextra \
		-c semantic_kv_manager.c -o semantic_kv_manager.o
	$(CC) -O3 -DUSE_RVV -march=rv64gcv  -funroll-loops -finline-functions \
		-ffast-math -ftree-vectorize -fopenmp -lpcre -Wall -Wextra \
		-c semantic_kv_manager_optimized.c -o semantic_kv_manager_optimized.o
	$(CC) -O3 -DUSE_RVV -march=rv64gcv -funroll-loops -finline-functions \
		-ffast-math -ftree-vectorize -fopenmp -lpcre -Wall -Wextra \
		runq.c kv_cache_manager.o semantic_kv_manager.o semantic_kv_manager_optimized.o \
		-lm -lpcre -o runq
	@echo "✓ runq built successfully with all optimizations"


.PHONY: win64
win64:
	x86_64-w64-mingw32-gcc -Ofast -D_WIN32 -o run.exe -I. run.c win.c
	x86_64-w64-mingw32-gcc -Ofast -D_WIN32 -o runq.exe -I. runq.c $(KV_SRCS) win.c

# compiles with gnu99 standard flags for amazon linux, coreos, etc. compatibility
.PHONY: rungnu
rungnu:
	$(CC) -Ofast -std=gnu11 -o run run.c -lm -lpcre
	$(CC) -Ofast -std=gnu11 -o runq runq.c $(KV_SRCS) -lm -lpcre

.PHONY: runompgnu
runompgnu:
	$(CC) -Ofast -fopenmp -std=gnu11 run.c  -lm -lpcre -o run
	$(CC) -Ofast -fopenmp -std=gnu11 runq.c $(KV_SRCS) -lm -lpcre -o runq

# run all tests
.PHONY: test
test:
	pytest

# run only tests for run.c C implementation (is a bit faster if only C code changed)
.PHONY: testc
testc:
	pytest -k runc

# run the C tests, without touching pytest / python
# to increase verbosity level run e.g. as `make testcc VERBOSITY=1`
VERBOSITY ?= 0
.PHONY: testcc
testcc:
	$(CC) -DVERBOSITY=$(VERBOSITY) -O3 -o testc test.c -lm -lpcre
	./testc

.PHONY: clean
clean:
	rm -f run
	rm -f runq
	rm -f *.o
