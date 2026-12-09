# Multi-node training

Training one net on several machines that come and go: spot GPUs on vast.ai / RunPod (mixed models, killed at any
time, WAN links of 10-500 Mbit/s and 20-150 ms), or a LAN. Everything is nwc's own C over TCP: no NCCL, no MPI.

| file | what |
|---|---|
| `src/net.c`, `src/net.h` | transport: frames, checksums, nonblocking connections, compression, collective codecs, fault injection |
| `src/coord.c` | the coordinator (`nwc coord`): membership, the collectives' hub, state relay, checkpoint store, job queue |
| `src/mnode.c`, `include/nt_net.h` | the worker: I/O thread, sync data parallel hooks, DiLoCo, checkpoints, data order, `nwc work` / `nwc jobs` |
| `src/dp.c` | the step's gradient all-reduces handed to the network as the backward pass produces them |
| `src/net_test.c` | tests: processes on localhost (`nwc test net_codec net_sync net_sync_gpu net_diloco_h1 net_hetero net_kill_join net_coord_restart net_resume net_ef net_jobs`) |
| `scripts/launch.sh` (`nwc launch`) | start a coordinator and workers over ssh / on RunPod pods |
| `examples/nets/net.h` | the Vesuvius nets train multi-node under `NWC_NET` |

## Topology: a hub

Workers connect to one coordinator (a rendezvous at host:port, run anywhere: `nwc coord 0.0.0.0:29400 state/`). The
collectives go through it: each worker sends its vector, the coordinator adds them (weighted) chunk by chunk as they
arrive and sends each chunk's mean back as soon as every live member has sent that chunk. That is a parameter-server
all-reduce; per worker it moves 2x the vector, as a ring does, but the coordinator's link carries 2Nx. Why a hub and not
a ring:

- **Reachability.** RunPod pods expose only ssh. A hub needs one tunnel a worker (`ssh -R`, what `nwc launch` does); a
  ring needs every neighbour pair reachable and re-wired when one dies.
- **Fault tolerance is local to the hub.** A worker that dies mid-collective holds up only the chunks it has not sent,
  until it is declared gone; the chunks are completed with whoever sent them (a chunk's mean over its contributors is
  an unbiased estimate). No ring to re-form, no partial sums to roll back.
- **Stragglers.** The hub sees who is late and moves on at a deadline; a late worker gets the result anyway.

The cost is the hub's bandwidth: fine for a handful of WAN nodes (whose own links are the bottleneck) and for DiLoCo,
which syncs rarely; for big LAN jobs a ring (or a tree of hubs) over the same transport is the next step.

## Transport (`src/net.c`)

Frames: a 64-byte header (magic, type, flags, wire and raw length, key, offset, total, two arguments) and a payload of at
most 64 MB, the whole frame covered by a 64-bit hash. A bad header or hash drops the connection; both sides reconnect
and redo what was in flight (every exchange is idempotent: contributions are keyed by collective, chunk and sender,
results by collective and chunk). Big messages are chunks (`NWC_NET_CHUNK` floats, 256K by default), queued as bulk
frames; control frames (heartbeats, round closings, joins) go ahead of bulk ones at frame boundaries, so a 200 MB
transfer does not starve the heartbeats. Payloads are optionally zstd- or lz4-compressed (`NWC_NET_ZSTD=level`,
`NWC_NET_LZ4=1`), kept only when smaller. Sockets are nonblocking with `TCP_NODELAY` and keepalive; connects time out.
Another transport (RDMA, QUIC) would replace `nconn_*` and `nn_connect` / `nn_listen`: the coordinator and workers
only queue frames and get whole frames back.

Collective codecs: `f32`; `bf16` (round to nearest even); `fp8`: e4m3 with one f32 scale a block of 256 (1.016 bytes a
value). The sender keeps the error (error feedback, `NWC_NET_EF=1`): what rounding lost is added to the next send, so
the sum of what is sent tracks the sum of the true values (`net_codec`: over 200 sends of fp8, within one quantum of the
block's largest; without it, small values next to large ones are lost every time). The coordinator decodes into f32,
averages in f32, and sends the mean back in bf16 (f32 under `f32`), the same bytes to every worker.

`NWC_NET_CHAOS="drop=p,delay=ms,corrupt=p,kill=p,seed=n"` injects faults: a frame send drops the connection with
probability p, waits up to ms, flips a byte (caught by the hash); `kill` makes a worker SIGKILL itself after a step.

## Membership

A worker connects, says HELLO (a random uuid, its name, the round it holds state for or none) and gets a slot (0-63:
its bit in the contributor masks, its share of the data order). Both sides heartbeat (`NWC_NET_HB`, 1 s). A member is
gone after `NWC_NET_TIMEOUT` (10 s) of silence, or `NWC_NET_GRACE` (3 s) after its connection closed (a killed process
closes it at once; a removed machine is caught by the timeout). A reconnecting member within the grace keeps its slot
and resends its contributions, so a dropped connection costs nothing.

States: *active* (in the collectives) and *joining*. A worker is active at once when it starts a group, when its state
is the group's (same round, or one behind), or when it starts from scratch with a group that has not finished a
collective (nodes that start together; `NWC_NET_MIN=n` makes the first ones wait for n). Otherwise it joins: the
coordinator asks a donor (the active member with the lowest slot) for its state at its next sync boundary (the end of a
step in sync mode, of a round in DiLoCo, with nothing in flight), relays it, and the joiner loads it (parameters,
optimiser state, the step / round counters, DiLoCo's global weights and outer momentum), says READY and is in every
collective from that round on. A donor that dies mid-transfer is replaced. With no group at all, a joiner gets the
checkpoint the coordinator keeps (below), or starts from scratch.

A worker that falls behind the group (its round finished and forgotten by the coordinator) is told to resync and
fetches state the same way: no node ever applies a stale result.

**Coordinator restart.** The coordinator keeps no state that matters: membership and rounds are rebuilt from the workers'
HELLOs. Its first `NWC_NET_SETTLE` seconds (3) after a start it holds contributions back while the workers reconnect;
each worker sends the result of the last collective it finished, so a worker that missed that result (the coordinator
died while sending it) gets the same bytes the others applied. The in-flight collective is then redone from the
resent contributions. `net_coord_restart` kills the coordinator mid-run, restarts it 1.5 s later on the same port, and
the run ends at exactly the weights of an undisturbed one (and the same under chaos: drops, delays, corrupt frames).

## Checkpoints and data order

Every `NWC_CKPT_EVERY` rounds (sync: steps) a worker snapshots its state (nwc's checkpoint format, `src/ckpt.c`, with
the multi-node counters as metadata and DiLoCo's host vectors as extra tensors) and writes it to `NWC_CKPT_DIR/latest.ckpt`
in a background thread (the previous one kept as `prev.ckpt`), then runs `NWC_CKPT_COPY` (e.g. `scp %s host:dir/`) if
set. With `NWC_CKPT_PUSH=1` the lowest slot of the last collective also sends it to the coordinator, which keeps it in
its state dir for a group that has lost every node. A worker resumes from its latest checkpoint at start, then joins.
Progress survives any single loss: every active node holds the full state, the coordinator none.

Data order is a pure function of the step: sample i of a step on slot s is item `perm_e(k mod N)` of a dataset of N,
`k = (round * slots + s) * lease + offset`, a 4-round Feistel permutation per epoch e (`NWC_NET_SEED`). No loader state
to lose: a resumed run reads exactly what it would have (`net_resume`, alone and as two DiLoCo workers, killed and
restarted), the slots read disjoint items, an epoch covers the dataset once when every slot is in use, and lease
positions left unused (fewer nodes than `NWC_NET_SLOTS`, DiLoCo rounds closed early) are skipped: a random subset of
the epoch, not a biased one.

## Sync data parallel (`NWC_NET_MODE=sync`)

For a LAN (or small nets on a WAN). `nt_grad` wraps each parameter gradient in an all-reduce even with one local GPU;
the step runs through `dp.c`, which reduces over the node's own replicas (`NWC_DEVICES`) first, then hands the gradient
to the network as soon as its kernel is done: on the CPU at once, on the GPU through a pinned copy on the communication
stream, handed over in order when the host reaches the first kernel that reads a result (the optimiser), by which time
the whole backward pass is queued. The step's gradients are one vector in production order (last layers first), cut in
chunks; a chunk is encoded and sent when its gradients are all there, so the first layers' gradients are still being
computed while the last layers' are on the wire. The optimiser kernel of a parameter waits only for its own chunks. Every
node applies the same mean, so the weights stay equal (bit for bit in the tests). Weights: each node's samples
(`NWC_NET_BATCH` per node may differ: a faster GPU takes a bigger batch, the mean is weighted by it).

Stragglers: a chunk is final at `NWC_NET_STRAGGLE` seconds (60) after its first contribution with whoever has sent it;
a member that missed a deadline is not waited for again until it catches up (it gets the results it missed from the
coordinator's cache and applies them, so it stays equal). `net_hetero`: a worker stalled 3 s with a 0.5 s deadline
holds the other up once, for 0.5 s.

## DiLoCo (`NWC_NET_MODE=diloco`)

For WANs. Each node takes H inner steps (`NWC_DILOCO_H`) with its own optimiser (the net's: AdamW, Muon), then the
nodes average the pseudo-gradient `global - local` (weighted by samples trained on in the round, compressed with error
feedback) and every node applies the same outer Nesterov SGD (`NWC_DILOCO_LR` 0.7, `NWC_DILOCO_MOM` 0.9) to the
global weights, kept on the host in f32, the same bytes on every node; the local weights restart from them. At H = 1 with
inner SGD, outer lr 1 and no momentum this is sync data parallel (`net_diloco_h1`: within 2.4e-7).

- **Adaptive rounds** (`NWC_DILOCO_ADAPT=1`, the default): the first node done with its H steps closes the round; the
  coordinator tells the others, who stop after their current step. Each node's share of a round scales with its speed,
  its weight in the average with its samples, and nobody waits more than one step of the slowest.
- **Streaming** (`NWC_DILOCO_FRAGS=F`): the weights in F fragments (parameter boundaries, about equal sizes), fragment f
  synced at inner steps `(f + 1) H / F mod H`, so the traffic is spread over the round. With `NWC_DILOCO_OVERLAP=tau` a
  fragment's exchange runs behind tau more inner steps; when its mean arrives the local weights become the new global
  ones plus the progress made since they were sent.
- **Stragglers** at the deadline are left out of a chunk; such a node rebases: its local weights become the new global
  ones plus its own progress since the last global ones, so its work lands in the next round.

## Not the same network: the job queue

Independent runs (sweeps, precision-search candidates, different nets) use the same coordinator as a queue:
`nwc jobs HOST:PORT add 'NWC_ACT=fp8 build/examples/nets/ufsm_tiny train 200'`, `nwc jobs HOST:PORT list`, and on each
machine `nwc work HOST:PORT` (output in `NWC_WORK_DIR/job-<id>.log`, its tail sent back). A job whose worker is lost
(killed, timed out) is queued again; a job dies with its worker (`PR_SET_PDEATHSIG`), so it runs to completion once. The
queue is journalled in the coordinator's state dir and survives its restart (`net_jobs`).

## Launching

`nwc launch` (`scripts/launch.sh`) starts the coordinator where it runs and one worker per `local[:devices[:gpus[:dir]]]`,
`[user@]host[:...]` or `pod:NAME[:...]` (a RunPod pod set up by /data/nwc-pods), each through `ssh -R` to the
coordinator, with its own `NWC_DEVICES`, `CUDA_VISIBLE_DEVICES`, `NWC_CACHE` and optional `NWC_CKPT_DIR`; a
`nwc.env` in a worker's dir sets machine-specific variables (`NWC_MCC`). The tuner and schedule caches are keyed by GPU
model, so a mixed group tunes each model once. Kill a worker (`kill -9`, remove the pod) and the group goes on; start a
worker again (the same command for it) and it rejoins.

## Measurements

Machines: c = RunPod RTX 5090 (also runs the coordinator, public TCP port), a = RunPod RTX PRO 4500, f = forlindesk2
RTX 5060 Ti (a home link: ~1.2 Mbit/s up, 13-54 down). RTT from f to the pods is 135-150 ms. Everything runs in bf16
with `NWC_TUNE=0 NWC_SEARCH=0`, at batch 2 per node for ufsm_tiny (1.34M params) and batch 1 for ultra (54M). The data
is random with targets derived from the input. The scripts are /data/multinode/exp.sh and batch*.sh on forlindesk2.

Single-node throughput, in samples/s:

| Net | c | a | f |
|---|---|---|---|
| ufsm_tiny | 40.5 | 25.4 | 15.3 |
| ultra | 13.7 | 9.9 | 4.8 |

Scaling. Efficiency is group throughput divided by the sum of the members' single-node throughput:

| Link | Net | Mode | Nodes | Samples/s | Efficiency |
|---|---|---|---|---|---|
| LAN (loopback, 2x 5060 Ti on f) | ufsm_tiny | sync f32 | 2 | 27.8 | 91% |
| LAN (loopback, 2x 5060 Ti on f) | ufsm_tiny | DiLoCo fp8, H=50 | 2 | 25.4 | 83% |
| WAN | ufsm_tiny | sync bf16 | c+a | 9.8 | 15% (0.24x of c alone) |
| WAN | ufsm_tiny | sync fp8 | c+a | 12.4 | 19% |
| WAN | ufsm_tiny | DiLoCo fp8, H=50, adaptive | c+a | 40.7 | 62% |
| WAN | ufsm_tiny | DiLoCo fp8, H=50, adaptive | c+a+f | 12.3 | 19% |
| WAN | ultra | sync bf16 | c+a | 0.5 | 2% (3.9 s a step) |
| WAN | ultra | DiLoCo fp8, H=100, adaptive | c+a | 15.5 | 66% |
| WAN | ultra | DiLoCo fp8, H=100, 4 streaming fragments, overlap 20 | c+a | 14.0 | 59% |

Notes on the table:
- The LAN GPUs were shared with another job at the time.
- In the c+a+f row, f spent 175 of 221 s sending its pseudo-gradient through its 1.2 Mbit/s uplink.
- With adaptive rounds, each node's step count follows its speed. For example, in the ufsm_tiny c+a DiLoCo run, c took 600 steps and a took 394.

Sync data parallel over the WAN is slower than one node. Its use is the LAN. DiLoCo is the WAN mode.

Loss at equal total samples, measured as the group loss against a single run on c:
- ultra (H=100):
  - DiLoCo: 0.0706 at 681 samples, and 0.0730 with streaming at 800 samples.
  - Single: 0.0728 at 800 samples.
  - The two are at parity.
- ufsm_tiny, a net that converges fast:
  - DiLoCo with H=50 has twice the loss: 0.0198 at 1988 samples, against 0.0099 for single at the same count.
  - In the long kill runs, DiLoCo with H=20 reached 0.0051 against 0.0042 for sync.
- Sync is the same arithmetic as one large batch. Coordinator restart and chaos are bit-exact, per net_coord_restart.

Recovery, measured over the WAN with c+a, ufsm_tiny, and the worker on a killed with `kill -9`:

| Event | Sync | DiLoCo (H=20) |
|---|---|---|
| Kill: the coordinator sees the disconnect | immediately | immediately |
| Kill: the node is dropped | 3.0 s (`NWC_NET_GRACE`) | 3.0 s |
| Kill: c's longest step | 3.4 s | 3.1 s |
| Rejoin: from HELLO to ready, including state | 1.26 s (16 MB) | 1.24 s (27 MB) |
| Rejoin: c's stall at the boundary where the joiner comes in | 17.8 s | 10.2 s |

On rejoin, the state is relayed from c through the coordinator to the new process. c's stall happens because the joiner's first steps compile and warm its caches.

A WAN connection that dropped mid-run (sync, round 1491) reconnected in 0.2 s, and the open collective was resent. If a node does not come back at all, the cost is the 3 s grace plus its straggler deadline.

## Not done

- RDMA / GPUDirect: the transport is TCP only (`nconn_*` is the seam). No ring or tree all-reduce: the hub's link bounds
  LAN scaling past a few nodes.
- vast.ai: nothing provider-specific is needed beyond ssh, but there is no `vast` launcher (instance creation, its port
  mapping: vast exposes chosen ports directly, so a worker could reach a public coordinator without tunnels).
- Sync data parallel has no automatic batch sizing by throughput (set `NWC_NET_BATCH` per node); DiLoCo's adaptive
  rounds are automatic.
- The coordinator is one process: if it is down, training waits (workers keep retrying) but nothing is lost. A standby
  coordinator would need the workers to know both addresses.
- No authentication or encryption of its own: run it behind ssh tunnels or a VPN (Tailscale).
