# GNU Make 3.81-compatible build rules.
ifeq ($(origin CC),default)
CC := clang
endif
CSTD ?= c23
WARN := -Wall -Wextra -Wpedantic -Wconversion
COMMON := -std=$(CSTD) $(WARN) -Iinclude
SAN := -fsanitize=address,undefined -fno-sanitize-recover=undefined
DEBUG := -O0 -g $(SAN)
RELEASE := -O2

.PHONY: all debug release test test-debug test-release clean
all: debug release
debug: build/debug/matrix_demo
release: build/release/matrix_demo

test: test-debug test-release
test-debug: build/debug/test_matrix_view build/debug/matrix_demo
	./build/debug/test_matrix_view
	sh tests/test_cli.sh ./build/debug/matrix_demo
test-release: build/release/test_matrix_view build/release/matrix_demo
	./build/release/test_matrix_view
	sh tests/test_cli.sh ./build/release/matrix_demo

build/debug/matrix_demo: build/debug/src/main.o build/debug/src/matrix_view.o build/debug/src/benchmark.o
	$(CC) $(LDFLAGS) $(SAN) $^ $(LDLIBS) -o $@
build/release/matrix_demo: build/release/src/main.o build/release/src/matrix_view.o build/release/src/benchmark.o
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@
build/debug/test_matrix_view: build/debug/tests/test_matrix_view.o build/debug/src/matrix_view.o
	$(CC) $(LDFLAGS) $(SAN) $^ $(LDLIBS) -o $@
build/release/test_matrix_view: build/release/tests/test_matrix_view.o build/release/src/matrix_view.o
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

build/debug/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(COMMON) $(CFLAGS) $(DEBUG) -UNDEBUG -MMD -MP -c $< -o $@
build/release/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(COMMON) $(CFLAGS) $(RELEASE) -UNDEBUG -MMD -MP -c $< -o $@

DEPS := $(foreach mode,debug release,$(addprefix build/$(mode)/,src/main.d src/matrix_view.d src/benchmark.d tests/test_matrix_view.d))
-include $(DEPS)

clean:
	rm -rf build
