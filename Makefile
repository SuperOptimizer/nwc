# nwc: built by microc's mcc, static on microc's C library.
#   make            build/nwc (the CLI and the tests) and build/libnwc.a
#   make check      build/nwc test
#   make examples   build/examples/*
# With microbuild beside mcc (an install's, pinned with it), on PATH or in ~/.local/bin (github.com/SuperOptimizer/microbuild;
# or MB=path) this is a shim over it and BUILD says how
# everything is built: the same commands, so the same bytes, with content-addressed caching shared across checkouts
# (no-op ~5 ms). Without it (MB=, or not installed) the rules below build it all as before.
# On Windows (mcc.exe, which make on Windows is part of: mcc.exe make) the output directory is out, not build: a Windows
# directory cannot hold the file BUILD and a directory build. Programs end in .exe there.
MCC   ?= $(HOME)/.local/mcc/mcc
WIN   := $(filter %.exe,$(MCC) $(wildcard $(MCC).exe))
ifneq ($(WIN),)
override MCC := $(subst \,/,$(firstword $(WIN)))
endif
HOST  := $(if $(WIN),windows-x64,linux-x64)
X     := $(if $(WIN),.exe)
BDEF  := $(if $(WIN),out,build)
B     ?= $(BDEF)
CFLAGS := -static -std=c23 -Werror=incompatible-pointer-types -Wall -Wextra -Wconversion -Werror -O2 -march=native -ffast-math -g -pthread -D_GNU_SOURCE -MMD -Iinclude -Isrc -Ithird_party/volcomp -Ithird_party/sfc
CUDA  ?= $(dir $(MCC))cuda
CFLAGS += -isystem $(CUDA)/include
# the third-party libraries (blosc, zstd, lz4, z): beside mcc, else in ~/.local/mcc's (a desk-install without them)
EXT   ?= $(firstword $(wildcard $(dir $(MCC))$(HOST)/ext/lib/libblosc.a $(HOME)/.local/mcc/$(HOST)/ext/lib/libblosc.a))
EXT   := $(patsubst %/lib/libblosc.a,%,$(EXT))
CFLAGS += -isystem $(EXT)/include
LIBS   := -L$(CUDA)/lib64 -L$(EXT)/lib -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread

MB ?= $(firstword $(wildcard $(dir $(MCC))microbuild$(X)) $(shell command -v microbuild 2>/dev/null) $(wildcard $(HOME)/.local/bin/microbuild$(X)))
ifneq ($(and $(strip $(MB)),$(filter $(BDEF),$(B))),)
# make's goals as microbuild's targets, in one run (files too: mega's `make -C nwc build/libnwc.a`); make's -s and -jN passed on
MBGOAL = $(if $(filter examples $(B)/examples/%,$(1)),:examples,$(if $(filter $(B)/libnwc.a,$(1)),:nwc,$(if $(filter $(B)/nwc$(X),$(1)),:nwc_bin,$(if $(filter all check,$(1)),:default))))
MBT := $(sort $(foreach g,$(or $(MAKECMDGOALS),all),$(call MBGOAL,$(g))))
all examples: mb
$(B)/nwc$(X) $(B)/libnwc.a: mb ;
$(B)/examples/%: mb ;
mb:
	@MCC='$(MCC)' CUDA='$(CUDA)' EXT='$(EXT)' $(MB) $(if $(findstring s,$(firstword -$(MAKEFLAGS))),-s) $(patsubst -j,,$(filter -j%,$(MAKEFLAGS))) $(MBT)
check: mb
	$(B)/nwc$(X) test
.PHONY: mb
else
# what an object depends on besides its sources and headers (-MMD): the compiler (its resolved path and cksum) and the
# flags. $(B)/.build-id holds them, rewritten (a new file, never in place) only when they change, and every object and
# example depends on it and on this Makefile: an incremental build after a switch of mcc or flags is a full one. (Without
# it, objects of two mccs linked into one binary: wrong winding --ref results that looked like miscompiles)
BUILDID := $(shell f=$$(readlink -f '$(MCC)'); echo "$$f $$(cksum < "$$f" 2>/dev/null | cut -d' ' -f1)") | $(CFLAGS) | $(LIBS)
STAMP   := $(B)/.build-id
$(shell mkdir -p '$(B)' && { [ "$$(cat '$(STAMP)' 2>/dev/null)" = '$(BUILDID)' ] || { printf '%s\n' '$(BUILDID)' > '$(STAMP).new' && mv '$(STAMP).new' '$(STAMP)'; }; })

LIBSRC := $(filter-out src/main.c %_test.c,$(wildcard src/*.c lib/*.c lib/vcd3d/*.c))
TSTSRC := $(wildcard src/*_test.c lib/*_test.c)
LIBOBJ := $(patsubst %.c,$(B)/%.o,$(LIBSRC))
TSTOBJ := $(patsubst %.c,$(B)/%.o,$(TSTSRC))
EXAMPLES := $(patsubst examples/%.c,$(B)/examples/%$(X),$(wildcard examples/*.c examples/nets/*.c))

all: $(B)/nwc$(X) $(B)/libnwc.a
$(B)/nwc$(X): $(B)/src/main.o $(TSTOBJ) $(LIBOBJ) $(STAMP)
	$(MCC) $(CFLAGS) -o $@ $(filter %.o,$^) $(LIBS)
$(B)/libnwc.a: $(LIBOBJ) $(STAMP)
	rm -f $@ && $(MCC) ar $@ $(LIBOBJ)
$(B)/%.o: %.c $(STAMP) Makefile
	@mkdir -p $(dir $@)
	$(MCC) $(CFLAGS) -c $< -o $@
$(B)/examples/nets/%$(X): examples/nets/%.c examples/nets/net.h examples/nets/srpair.h examples/nets/scrollnet.h examples/nets/srupscale.h examples/ss3d_painter.h examples/inkpaint.h $(B)/libnwc.a $(STAMP) Makefile
	@mkdir -p $(dir $@)
	$(MCC) $(CFLAGS) -o $@ $< $(B)/libnwc.a $(LIBS)
$(B)/examples/%$(X): examples/%.c examples/ss3d_painter.h examples/inkpaint.h $(B)/libnwc.a $(STAMP) Makefile
	@mkdir -p $(dir $@)
	$(MCC) $(CFLAGS) -o $@ $< $(B)/libnwc.a $(LIBS)
$(B)/src/emit.o $(B)/src/ref.o: src/mxq.inc
$(B)/lib/sfc.o $(B)/lib/wds.o $(B)/lib/wds_item.o: CFLAGS += -fno-finite-math-only   # (surfcomp checks NaNs; wds matches numpy bit for bit)
$(B)/lib/sfc.o: CFLAGS += -Wno-error -w   # third_party/sfc, vendored unmodified
$(B)/lib/vcd3d/%.o: CFLAGS += -fno-finite-math-only -Wno-error -w -Ithird_party/vc_delta3d/include -Ithird_party/vc_delta3d/src   # third_party/vc_delta3d, vendored unmodified
$(B)/lib/data_test.o: lib/testdata/vcd3d_l4_21_3_10.bin lib/testdata/vcd3d_l4_21_12_6.bin lib/testdata/vcd3d_l4_21_12_7.bin
$(B)/src/freeze_files.o: frozen/rt.h frozen/rt.c frozen/main.c frozen/one.c src/pool.c lib/data.c include/nt.h include/nt_data.h third_party/volcomp/volcomp.h
examples: $(EXAMPLES)
check: $(B)/nwc$(X)
	$(B)/nwc$(X) test
-include $(shell find $(B) -name '*.d' 2>/dev/null)
endif
lint:
	sh scripts/lint.sh
clean:
	rm -rf $(B)
.PHONY: lint all examples check clean
