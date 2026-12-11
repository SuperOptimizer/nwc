"""hfrefs.py REPO DIR...: upload each DIR's files, zstd -19 --long (HFUP_STAGE holds them), to the private HF model repo REPO (created if missing) under DIR's
basename, one commit per file (resumable: a file already there with its size is skipped), throttled to HFUP_KBPS
(300 KB/s) so the desk's uplink keeps room for the others. The token is read from ~/huggingface, never printed."""
import os, sys, time
os.environ["HF_HUB_DISABLE_XET"] = "1"   # (plain LFS over HTTP: its body is read through the throttle below)
from huggingface_hub import HfApi, CommitOperationAdd
tok = open(os.path.expanduser("~/huggingface")).read().strip()
api = HfApi(token=tok)
repo = sys.argv[1]
rate = int(os.environ.get("HFUP_KBPS", "300")) * 1024
import io
class Slow(io.BufferedReader):   # (the hub wants a binary file: a buffered reader whose read() keeps to the rate when on)
    def __init__(self, p):
        super().__init__(io.FileIO(p, "rb")); self.on = False; self.t0 = None; self.n = 0
    def read(self, k=-1):
        b = super().read(k if k is not None and k >= 0 else -1)
        if self.on and b:
            if self.t0 is None: self.t0 = time.time()
            self.n += len(b); ahead = self.n / rate - (time.time() - self.t0)
            if ahead > 0: time.sleep(ahead)
        return b
api.create_repo(repo, private=True, exist_ok=True)
have = {f.path: f.size for f in api.list_repo_tree(repo, recursive=True) if hasattr(f, "size")}
t0 = time.time(); sent = 0
import subprocess
ST = os.environ.get("HFUP_STAGE", "/data/ovs/hfstage")
for old in [p for p in have if not p.endswith(".zst") and p != ".gitattributes"]:   # (raw files of an earlier try)
    api.delete_file(old, repo, commit_message=f"drop raw {old}: zstd only"); have.pop(old)
for d in sys.argv[2:]:
    base = os.path.basename(d.rstrip("/"))
    os.makedirs(os.path.join(ST, base), exist_ok=True)
    for name in sorted(os.listdir(d)):
        # (zstd -19 --long, kept in the stage dir: nothing raw goes over the wire; fetched, it is decompressed on load)
        z = os.path.join(ST, base, name + ".zst")
        if not os.path.exists(z):
            subprocess.run(["nice", "-n", "19", "zstd", "-q", "-19", "-T4", "--long=27", "-o", z + ".t", os.path.join(d, name)], check=True)
            os.rename(z + ".t", z)
        p = z; rp = f"{base}/{name}.zst"; sz = os.path.getsize(p)
        if have.get(rp) == sz: continue
        f = Slow(p)
        op = CommitOperationAdd(path_in_repo=rp, path_or_fileobj=f)   # (hashed here, unthrottled)
        f.on = True; f.seek(0)
        for t in range(5):
            try:
                api.create_commit(repo, operations=[op], commit_message=f"add {rp}"); break
            except Exception as e:
                print(f"hfrefs: {rp}: {type(e).__name__}: {str(e)[:200]}: again in 60 s", flush=True); time.sleep(60)
                f.t0 = None; f.n = 0; f.seek(0)
        else:
            sys.exit(f"hfrefs: {rp} failed 5 times")
        sent += sz
        print(f"hfrefs: {rp} {sz / 1e6:.1f} MB; {sent / 1e9:.2f} GB in {(time.time() - t0) / 60:.0f} min", flush=True)
print("hfrefs: done")
