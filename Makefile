CC ?= cc
CFLAGS ?= -O3 -Wall -Wextra -shared -fPIC

.PHONY: kernel clean test

kernel: lib_soma_kernel.so

lib_soma_kernel.so: _soma_kernel.c
	$(CC) $(CFLAGS) -o $@ $< -lm

clean:
	rm -f lib_soma_kernel.so

test:
	python3 bench_soma_v3.py bench
