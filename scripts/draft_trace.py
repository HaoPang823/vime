"""Analyze a single actor rank-zero Nsight Systems SQLite capture. Standard library only."""
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path


def union(xs):
    out = []
    for a, b in sorted(xs):
        if a >= b:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def intersect(xs, ys):
    x, y = union(xs), union(ys)
    i = j = 0
    out = []
    while i < len(x) and j < len(y):
        a, b = x[i]
        c, d = y[j]
        if max(a, c) < min(b, d):
            out.append((max(a, c), min(b, d)))
        if b <= d:
            i += 1
        else:
            j += 1
    return out


def ms(xs):
    return sum(b - a for a, b in union(xs)) / 1e6


def analyze(db):
    strings = dict(db.execute("select id,value from StringIds"))
    def name(i):
        return strings.get(i, str(i))

    marks = defaultdict(list)
    for a, b, tid, text, idx in db.execute(
        "select start,end,globalTid,text,textId from NVTX_EVENTS where end>start"
    ):
        label = text or name(idx)
        if label.startswith("VIME/"):
            marks[label[5:]].append((a, b, tid))
    if len(marks["target_send"]) != 1:
        raise ValueError("Expected one VIME/target_send. Check worker, capture version and NVTX tracing.")
    start, end, tid = marks["target_send"][0]
    pid = tid >> 24
    def stage(t, thread):
        for label, ranges in marks.items():
            for left, right, owner in ranges:
                if thread == owner and left <= t < right:
                    return label
        return "other"

    launches = {}
    calls = []
    tables = {row[0] for row in db.execute("select name from sqlite_master")}
    for tbl in ("CUPTI_ACTIVITY_KIND_DRIVER", "CUPTI_ACTIVITY_KIND_RUNTIME"):
        if tbl not in tables:
            continue
        for a, b, thread, corr, idx in db.execute(
            f"select start,end,globalTid,correlationId,nameId from {tbl}"
        ):
            if thread >> 24 != pid:
                continue
            label = stage(a, thread)
            launches[corr] = label
            calls.append((b-a, label, name(idx), a-start))
    if not launches:
        raise ValueError("Missing CPU launch records")
    groups = defaultdict(list)
    heavy = defaultdict(list)
    devices = set()
    linked = count = 0
    for a, b, corr, idx, device, proc, stream in db.execute(
        "select start,end,correlationId,demangledName,deviceId,globalPid,streamId "
        "from CUPTI_ACTIVITY_KIND_KERNEL"
    ):
        if proc >> 24 != pid:
            continue
        devices.add(device)
        count += 1
        linked += corr in launches
        label = launches.get(corr, "unknown")
        kernel = name(idx)
        span = (a, b)
        groups["any_kernel"].append(span)
        heavy[(label, stream, kernel)].append(span)
        if re.search("nccl", kernel, re.I):
            groups["nccl"].append(span)
        elif label == "train":
            groups["train_gpu"].append(span)
            if re.search(r"gemm|cutlass.*(?:mma|matmul)|matmul|[hsb]168[0-9]|xmma", kernel, re.I):
                groups["gemm"].append(span)
    if len(devices) != 1:
        raise ValueError(f"Expected one actor device, got {devices}")
    target = [(start, end)]
    comm = intersect(groups["nccl"], target)
    result = {"target_wall": ms(target), "nccl_in_target": ms(comm)}
    print(f"launch correlations {linked}/{count}, device={devices}")
    for label, ranges in marks.items():
        result[label+"_host"] = ms([(a,b) for a,b,_ in ranges])
    for label in ("train_gpu", "gemm"):
        result[label] = ms(groups[label])
        result["nccl_x_"+label] = ms(intersect(comm, groups[label]))
    for key, val in result.items():
        print(f"{key:25} {val:10.3f} ms")
    if not comm or ("train" in marks and not groups["gemm"]):
        print("WARNING: missing NCCL or GEMM matches. Check kernel names before interpreting zeros.")
    print("Longest host API calls: duration_ms, stage, API, start_ms relative to target")
    for dur, label, api, offset in sorted(calls, reverse=True)[:12]:
        print(round(dur/1e6, 3), label, api, round(offset/1e6, 3))
    print("Top kernels by union ms, launch stage, stream, name")
    for key in sorted(heavy, key=lambda k: ms(heavy[k]), reverse=True)[:20]:
        print(round(ms(heavy[key]), 3), key[0], key[1], key[2][:110])
    return result


if __name__ == "__main__":
    analyze(sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+"?mode=ro", uri=True))
