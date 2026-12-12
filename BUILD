# nwc, built by microbuild (github.com/SuperOptimizer/microbuild): the same commands as the Makefile, so the same bytes.
#   microbuild              build/nwc and build/libnwc.a
#   microbuild :examples    build/examples/*
#   microbuild test :quick  build/nwc test --quick (CPU)
MCC = env("MCC", env("HOME") + "/.local/mcc/mcc")
CUDA = env("CUDA", dir(MCC) + "cuda")
# the third-party libraries (blosc, zstd, lz4, z): beside mcc, else in ~/.local/mcc's
EXT = env("EXT", dir(MCC) + "linux-x64/ext" if exists(dir(MCC) + "linux-x64/ext/lib/libblosc.a") else env("HOME") + "/.local/mcc/linux-x64/ext")

CFLAGS = ["-static", "-std=c23", "-Werror=incompatible-pointer-types", "-Wall", "-Wextra", "-Wconversion", "-Werror", "-O2",
          "-march=native", "-ffast-math", "-g", "-pthread", "-D_GNU_SOURCE", "-MMD", "-Iinclude", "-Isrc", "-Ithird_party/volcomp",
          "-Ithird_party/sfc", "-isystem", CUDA + "/include", "-isystem", EXT + "/include"] + words(env("NWC_CFLAGS", ""))
LIBS = ["-L" + CUDA + "/lib64", "-L" + EXT + "/lib", "-lcudart", "-lblosc", "-lzstd", "-llz4", "-lz", "-lm", "-lpthread"]

# (surfcomp checks NaNs; wds matches numpy bit for bit; third_party/sfc is vendored unmodified)
PER_SRC = {
    "lib/sfc.c": ["-fno-finite-math-only", "-Wno-error", "-w"],
    "lib/wds.c": ["-fno-finite-math-only"],
    "lib/wds_item.c": ["-fno-finite-math-only"],
}
EMBEDS = {
    "src/freeze_files.c": ["frozen/rt.h", "frozen/rt.c", "frozen/main.c", "src/pool.c", "lib/data.c", "include/nt.h",
                           "include/nt_data.h", "third_party/volcomp/volcomp.h"],
    "src/emit.c": ["src/mxq.inc"],
    "src/ref.c": ["src/mxq.inc"],
}

c_library(
    name = "nwc",
    cc = MCC,
    srcs = glob(["src/*.c", "lib/*.c"], exclude = ["src/main.c", "**/*_test.c"]),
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
    linkopts = LIBS,
)

filegroup(name = "default", srcs = [":nwc_bin", ":nwc"])

c_binaries(
    name = "examples",
    cc = MCC,
    srcs = glob(["examples/*.c", "examples/nets/*.c"]),
    inputs = ["examples/nets/net.h"],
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
