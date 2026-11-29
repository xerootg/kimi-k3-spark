#!/usr/bin/env python3
"""Expert routing histogram from an LLAMA_EXPERT_STORE_TRACE file (patch 0081 records: int32 layer, n_ids, kind, ids...).

Kinds: 0 decode fill of one token, 1 decode fill of several columns, 2 prompt ubatch through the prefill bank (selections
with multiplicity), 3 staged prefill (the set of used experts). Frequencies and coverage come from kinds 0 and 1 only;
the never-selected set from every kind. Prompts of up to 32 tokens pass through the decode fill and appear as kind 1. Traces written before patch 0081 (no kind field) are not readable here.

Written for the cold-expert study on GLM-5.3-Flash (2026-11-29): the file comes from every fill path (patch
0081), so a record may be a single-token fill (8 ids), several decode columns (8 * columns, up to 64) or a prompt
ubatch's selections for one layer (up to tokens * 8, 16384 for a 2048-token ubatch). Partial trailing records of
a live file are counted as bad and stop the read. Any layer set is accepted (Flash has 42 routed layers in a 46-layer model); nothing is inferred
about tokens. Prints, per layer and overall, how many experts were never selected, the share of selections
covered by the hottest N experts, and the store bytes those never-selected experts occupy.
Usage: trace_hist.py TRACE [--n-expert 288] [--record-mb 8.4] [--top 8912] [--csv out.csv]
"""
import argparse, collections, struct, sys

ap = argparse.ArgumentParser()
ap.add_argument("trace"); ap.add_argument("--n-expert", type=int, default=288)
ap.add_argument("--record-mb", type=float, default=8.4, help="store record size for the GB figures")
ap.add_argument("--top", type=int, default=8912, help="cache slots: coverage of the hottest TOP experts overall")
ap.add_argument("--csv", default="", help="write layer,expert,count rows")
a = ap.parse_args()

# two tallies: `seen` counts every record for the never-selected question; `counts` (frequencies, coverage) uses the
# decode kinds only, because a prompt record lists a ubatch's selections with multiplicity and a staged record is a set
counts = collections.defaultdict(lambda: [0] * a.n_expert)
seen = collections.defaultdict(lambda: [0] * a.n_expert)
records = selections = bad = prompt_records = 0
by_kind = collections.Counter()
with open(a.trace, "rb") as f:
    while True:
        hdr = f.read(12)
        if len(hdr) == 0:
            break
        if len(hdr) < 12:
            bad += 1  # a header cut short: the writer flushes every 1024 records, so a live file ends like this
            break
        layer, n_ids, kind = struct.unpack("<iii", hdr)
        if kind not in (0, 1, 2, 3):
            bad += 1  # not a patch-0081 record (an older trace, or corruption)
            break
        # a prompt ubatch of 2048 tokens x 8 experts is 16384 ids per layer; anything far above that is corruption
        if n_ids <= 0 or n_ids > (1 << 20):
            bad += 1
            break
        data = f.read(4 * n_ids)
        if len(data) < 4 * n_ids:
            bad += 1  # a record cut short (live file)
            break
        ids = struct.unpack("<%di" % n_ids, data)
        decode = kind in (0, 1)
        by_kind[kind] += 1
        row = counts[layer] if decode else None
        srow = seen[layer]
        if not decode:
            prompt_records += 1
        for e in ids:
            if 0 <= e < a.n_expert:
                srow[e] += 1
                if decode:
                    row[e] += 1
                    selections += 1
            else:
                bad += 1
        records += 1

layers = sorted(seen)
print(f"{a.trace}: {records} fill records (kinds {dict(sorted(by_kind.items()))}), {selections} decode expert selections over {len(layers)} layers, {bad} bad ids/records")
if not layers:
    print("no complete records: nothing to report")
    sys.exit(2)
never_total = 0
for l in layers:
    row = counts[l]
    never = sum(1 for c in seen[l] if c == 0)  # never selected by any path, prompts included
    never_total += never
    srt = sorted(row, reverse=True)
    tot = sum(row) or 1
    cover = [sum(srt[:k]) / tot for k in (64, 128, 192, 256)]
    print(f"  layer {l:3d}: never selected {never:3d}/{a.n_expert}, hottest 64/128/192/256 cover "
          + "/".join(f"{100*c:5.1f}" for c in cover) + " % of selections")
all_pairs = sorted(((c, l, e) for l in layers for e, c in enumerate(counts[l])), reverse=True)
tot = sum(c for c, l, e in all_pairs) or 1
cover_top = sum(c for c, l, e in all_pairs[:a.top]) / tot
n_pairs = len(layers) * a.n_expert
print(f"overall: {never_total} of {n_pairs} experts never selected by any path ({100*never_total/n_pairs:.1f} %, {never_total*a.record_mb/1024:.1f} GB of store); "
      f"the hottest {a.top} experts cover {100*cover_top:.2f} % of decode selections")
if a.csv:
    with open(a.csv, "w") as out:
        out.write("layer,expert,decode_count,any_count\n")
        for l in layers:
            for e, c in enumerate(counts[l]):
                out.write(f"{l},{e},{c},{seen[l][e]}\n")
