# nwc: built by microc's mcc, static on microc's C library.
#   make            build/nwc (the CLI and the tests) and build/libnwc.a
#   make check      build/nwc test
#   make examples   build/examples/*
MCC   ?= $(HOME)/.local/mcc/mcc
B     ?= build
CFLAGS := -static -std=c23 -Werror=incompatible-pointer-types -Wall -Wextra -Wconversion -Werror -O2 -march=native -ffast-math -g -pthread -D_GNU_SOURCE -MMD -Iinclude -Isrc -Ithird_party/volcomp -Ithird_party/sfc
CUDA  ?= $(dir $(MCC))cuda
CFLAGS += -isystem $(CUDA)/include
# the third-party libraries (blosc, zstd, lz4, z): beside mcc, else in ~/.local/mcc's (a desk-install without them)
EXT   ?= $(firstword $(wildcard $(dir $(MCC))linux-x64/ext/lib/libblosc.a $(HOME)/.local/mcc/linux-x64/ext/lib/libblosc.a))
EXT   := $(patsubst %/lib/libblosc.a,%,$(EXT))
CFLAGS += -isystem $(EXT)/include
LIBS   := -L$(CUDA)/lib64 -L$(EXT)/lib -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread

# what an object depends on besides its sources and headers (-MMD): the compiler (its resolved path and cksum) and the
# flags. $(B)/.build-id holds them, rewritten (a new file, never in place) only when they change, and every object and
# example depends on it and on this Makefile: an incremental build after a switch of mcc or flags is a full one. (Without
# it, objects of two mccs linked into one binary: wrong winding --ref results that looked like miscompiles)
BUILDID := $(shell f=$$(readlink -f '$(MCC)'); echo "$$f $$(cksum < "$$f" 2>/dev/null | cut -d' ' -f1)") | $(CFLAGS) | $(LIBS)
STAMP   := $(B)/.build-id
$(shell mkdir -p '$(B)' && { [ "$$(cat '$(STAMP)' 2>/dev/null)" = '$(BUILDID)' ] || { printf '%s\n' '$(BUILDID)' > '$(STAMP).new' && mv '$(STAMP).new' '$(STAMP)'; }; })

LIBSRC := $(filter-out src/main.c %_test.c,$(wildcard src/*.c lib/*.c))
TSTSRC := $(wildcard src/*_test.c lib/*_test.c)
LIBOBJ := $(patsubst %.c,$(B)/%.o,$(LIBSRC))
TSTOBJ := $(patsubst %.c,$(B)/%.o,$(TSTSRC))
EXAMPLES := $(patsubst examples/%.c,$(B)/examples/%,$(wildcard examples/*.c examples/nets/*.c))

all: $(B)/nwc $(B)/libnwc.a
$(B)/nwc: $(B)/src/main.o $(TSTOBJ) $(LIBOBJ) $(STAMP)
	$(MCC) $(CFLAGS) -o $@ $(filter %.o,$^) $(LIBS)
$(B)/libnwc.a: $(LIBOBJ) $(STAMP)
	rm -f $@ && $(MCC) ar $@ $(LIBOBJ)
$(B)/%.o: %.c $(STAMP) Makefile
	@mkdir -p $(dir $@)
	$(MCC) $(CFLAGS) -c $< -o $@
$(B)/examples/nets/%: examples/nets/%.c examples/nets/net.h $(B)/libnwc.a $(STAMP) Makefile
	@mkdir -p $(dir $@)
	$(MCC) $(CFLAGS) -o $@ $< $(B)/libnwc.a $(LIBS)
$(B)/examples/%: examples/%.c $(B)/libnwc.a $(STAMP) Makefile
	@mkdir -p $(dir $@)
	$(MCC) $(CFLAGS) -o $@ $< $(B)/libnwc.a $(LIBS)
$(B)/src/emit.o $(B)/src/ref.o: src/mxq.inc
$(B)/lib/sfc.o $(B)/lib/wds.o $(B)/lib/wds_item.o: CFLAGS += -fno-finite-math-only   # (surfcomp checks NaNs; wds matches numpy bit for bit)
$(B)/lib/sfc.o: CFLAGS += -Wno-error -w   # third_party/sfc, vendored unmodified
$(B)/src/freeze_files.o: frozen/rt.h frozen/rt.c frozen/main.c src/pool.c lib/data.c include/nt.h include/nt_data.h third_party/volcomp/volcomp.h
examples: $(EXAMPLES)
check: $(B)/nwc
	$(B)/nwc test
lint:
	sh scripts/lint.sh
clean:
	rm -rf $(B)
.PHONY: lint all examples check clean
-include $(shell find $(B) -name '*.d' 2>/dev/null)
