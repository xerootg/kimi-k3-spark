#!/usr/bin/env python3
"""Gold check through the production pod (run on the Spark host). Prints md5 and tok/s only; the API key stays in memory."""
import hashlib
import json
import subprocess
import sys
import time
import urllib.request

pid = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()[0]
env = subprocess.run(["sudo", "-n", "cat", f"/proc/{pid}/environ"], capture_output=True, text=True).stdout.split("\0")
key = [e.split("=", 1)[1] for e in env if e.startswith("LLAMA_API_KEY=")][0]
ip = subprocess.run(["sudo", "-n", "nsenter", "-t", pid, "-n", "hostname", "-I"], capture_output=True, text=True).stdout.split()[0]
url = f"http://{ip}:8080"
with urllib.request.urlopen(urllib.request.Request(url + "/health"), timeout=10) as r:
    print("health", r.read().decode()[:80], "pod", ip)
body = {"prompt": "Write a Python quicksort function and explain it.", "temperature": 0, "seed": 1, "n_predict": 256,
        "cache_prompt": False, "ignore_eos": True}
for rnd in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2):
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    tm = d["timings"]
    print(f"round {rnd}: md5 {hashlib.md5(d['content'].encode()).hexdigest()[:10]} decode {tm['predicted_per_second']:.2f} tok/s "
          f"prompt {tm['prompt_n']} tok in {tm['prompt_ms']:.0f} ms, wall {time.time()-t:.1f} s")
