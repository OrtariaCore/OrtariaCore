#!/usr/bin/env python3
"""os/models.txt from the catalogue of the application:  os/models.py catalogue.json > os/models.txt
Addresses, sizes and sums are written there once, by hand; this only copies them."""
import json, sys

TAKE = {"qwen4": ("qwen4", "-"), "nemochonk-s": ("nemochonk", "normal"), "nemochonk-xxs": ("nemochonk", "compact"),
        "glimmer-24": ("glimmer", "24"), "glimmer-16": ("glimmer", "16"), "glimmer-12": ("glimmer", "12")}
c = json.load(open(sys.argv[1], encoding="utf-8"))
print("# Made by os/models.py.  file: model, version, name, bytes, SHA-256, address.  The first file of a version is the model itself.\n"
      "# experts: model, version, MiB of all its experts.")
have = {v["id"]: v for m in c["models"] for v in m["variants"]}
for i, (model, version) in TAKE.items():
    v = have[i]
    assert v["state"] == "ready", i
    if "experts_mib" in v: print("experts", model, version, v["experts_mib"])
    for name in [v["main"], *v.get("more", []), v.get("draft"), v.get("vision")]:
        if not name: continue
        f = c["files"][name]
        # put together by the application from two files; the same bytes are published whole
        if "recipe" in f: f = {**f, "repo": "OrtariaCore/NemoChonk-Nano-95B-GGUF", "revision": "c93703500e3a91554365b7dc31530fc3b2277aee", "path": name}
        print("file", model, version, name, f["bytes"], f["sha256"], f"{c['host']}/{f['repo']}/resolve/{f['revision']}/{f['path']}")
