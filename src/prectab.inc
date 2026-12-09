/* nwc's precision table, version 1: NWC_PREC=auto's (the default on the GPU) choice per calibrated net (prec.c tab_line).
   One string a net and mode: "name mode signature sites choice", the choice one character a site (f f32, b bf16, 8 fp8, 4 mx4;
   prec.c's header). Made by scripts/preccal.sh (NWC_PREC=search over examples/nets, once); a net whose graph changes falls back
   to the rules until it is calibrated again. */
