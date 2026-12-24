# nwc, built by microbuild (github.com/SuperOptimizer/microbuild): the same commands as the Makefile, so the same bytes.
#   microbuild              build/nwc and build/libnwc.a
#   microbuild :examples    build/examples/*
#   microbuild test :quick  build/nwc test --quick (CPU)
# on Windows (the install has an mcc.exe) everything goes to out/ instead: a Windows directory cannot hold both BUILD and build
MCC = env("MCC", env("HOME") + "/.local/mcc/" + ("mcc.exe" if exists(env("HOME") + "/.local/mcc/mcc.exe") else "mcc"))
WIN = exists(dir(MCC) + "mcc.exe")
workspace(out = "out" if WIN else "build")
HOST = "windows-x64" if WIN else "linux-x64"
CUDA = env("CUDA", dir(MCC) + "cuda")
# the third-party libraries (blosc, zstd, lz4, z): beside mcc, else in ~/.local/mcc's
EXT = env("EXT", dir(MCC) + HOST + "/ext" if exists(dir(MCC) + HOST + "/ext/lib/libblosc.a") else env("HOME") + "/.local/mcc/" + HOST + "/ext")

CFLAGS = ["-static", "-std=c23", "-Werror=incompatible-pointer-types", "-Wall", "-Wextra", "-Wconversion", "-Werror", "-O2",
          "-march=native", "-ffast-math", "-g", "-pthread", "-D_GNU_SOURCE", "-MMD", "-Iinclude", "-Isrc", "-Ithird_party/volcomp",
          "-Ithird_party/sfc", "-isystem", CUDA + "/include", "-isystem", EXT + "/include"] + words(env("NWC_CFLAGS", ""))
LIBS = ["-L" + CUDA + "/lib64", "-L" + EXT + "/lib", "-lcudart", "-lblosc", "-lzstd", "-llz4", "-lz", "-lm", "-lpthread"]

# third_party/vc_delta3d, vendored unmodified: lib/vcd3d/*.c, one wrapper per source (the Makefile's pattern rule)
VCD3 = ["-fno-finite-math-only", "-Wno-error", "-w", "-Ithird_party/vc_delta3d/include", "-Ithird_party/vc_delta3d/src"]
# (surfcomp checks NaNs; wds matches numpy bit for bit; third_party/sfc is vendored unmodified)
PER_SRC = {
    "lib/sfc.c": ["-fno-finite-math-only", "-Wno-error", "-w"],
    "lib/vcd3d/api.c": VCD3,
    "lib/vcd3d/delta_filter.c": VCD3,
    "lib/vcd3d/header.c": VCD3,
    "lib/vcd3d/indexed_decode.c": VCD3,
    "lib/vcd3d/indexed_encode.c": VCD3,
    "lib/vcd3d/legacy.c": VCD3,
    "lib/vcd3d/ng_fast.c": VCD3,
    "lib/vcd3d/ng_fit.c": VCD3,
    "lib/vcd3d/ng_fixed128.c": VCD3,
    "lib/vcd3d/ng_fixed256.c": VCD3,
    "lib/vcd3d/ng_fixed32.c": VCD3,
    "lib/vcd3d/ng_fixed64.c": VCD3,
    "lib/vcd3d/ng_frame_decode.c": VCD3,
    "lib/vcd3d/ng_frame_encode.c": VCD3,
    "lib/vcd3d/ng_medium.c": VCD3,
    "lib/vcd3d/ng_native_common.c": VCD3,
    "lib/vcd3d/ng_native_decode.c": VCD3,
    "lib/vcd3d/ng_native_encode.c": VCD3,
    "lib/vcd3d/ng_predict.c": VCD3,
    "lib/vcd3d/ng_presets.c": VCD3,
    "lib/vcd3d/ng_screen.c": VCD3,
    "lib/vcd3d/ng_search.c": VCD3,
    "lib/vcd3d/ng_select.c": VCD3,
    "lib/vcd3d/ng_slow.c": VCD3,
    "lib/vcd3d/ng_split.c": VCD3,
    "lib/vcd3d/ng_stream.c": VCD3,
    "lib/vcd3d/ng_thresholds.c": VCD3,
    "lib/vcd3d/rans.c": VCD3,
    "lib/vcd3d/selector.c": VCD3,
    "lib/wds.c": ["-fno-finite-math-only"],
    "lib/wds_item.c": ["-fno-finite-math-only"],
}
EMBEDS = {
    "src/freeze_files.c": ["frozen/rt.h", "frozen/rt.c", "frozen/main.c", "frozen/one.c", "src/pool.c", "lib/data.c", "include/nt.h",
                           "include/nt_data.h", "third_party/volcomp/volcomp.h"],
    "src/emit.c": ["src/mxq.inc"],
    "src/ref.c": ["src/mxq.inc"],
}

c_library(
    name = "nwc",
    cc = MCC,
    srcs = glob(["src/*.c", "lib/*.c", "lib/vcd3d/*.c"], exclude = ["src/main.c", "**/*_test.c"]),
    copts = CFLAGS,
    per_src_copts = PER_SRC,
    per_src_inputs = EMBEDS,
    ar = ["$cc", "ar", "$out", "$objs"],
)

c_binary(
    name = "nwc_bin",
    out = "nwc",
    cc = MCC,
    srcs = ["src/main.c"] + glob(["src/*_test.c", "lib/*_test.c"]),
    objs = [":nwc"],
    copts = CFLAGS,
    per_src_inputs = {"lib/data_test.c": glob(["lib/testdata/vcd3d_*.bin"])},
    linkopts = LIBS,
)

filegroup(name = "default", srcs = [":nwc_bin", ":nwc"])

c_binaries(
    name = "examples",
    cc = MCC,
    srcs = glob(["examples/*.c", "examples/nets/*.c"]),
    inputs = ["examples/nets/net.h", "examples/nets/srpair.h", "examples/nets/scrollnet.h", "examples/nets/srupscale.h", "examples/ss3d_painter.h", "examples/inkpaint.h"],
    deps = [":nwc"],
    copts = CFLAGS,
    linkopts = LIBS,
)

test(
    name = "quick",
    cmd = [":nwc_bin", "test", "--quick"],
    env = {"MCUDA_BACKEND": "cpu", "NWC_TEST_J": env("NWC_TEST_J", "4"), "NWC_TUNE": "0", "NWC_SEARCH": "0"},
    cache = False,
)
