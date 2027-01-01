"""Optional expert routing probe for trace_rounds.py. Never part of the timed server."""

from collections import Counter, defaultdict
from itertools import chain


def instrument_routes(folder, before):
    # One packed word per visit and row, plus the verification width.
    # Reserve a separate page after the normal 64 MiB scratch allocation.
    def replace_once(name, marker, replacement):
        path = folder / name
        source = path.read_text()
        if source.count(marker) != 1:
            raise ValueError(f"Changed route probe location in {name}: {marker}")
        path.write_text(source.replace(marker, replacement))

    replace_once("native.blood", "ng_alloc(67108864)?", "ng_alloc(67112960)?")
    with (folder / "native.blood").open("a") as f:
        f.write("""
@kernel("record_routes", max_threads: 32)
pub fn record_routes(src: std.gpu.Ptr<u32>, width: u32, visit: u64, dest: std.gpu.Ptr<u64>) {
    let t = std.gpu.tid_x()
    if t == 0 && visit == 0 { dest[384] = width.to_u64() }
    if t < width {
        let word = 0u64
        for k in 0u64..8u64 {
            word = (word << 8) | src[8 * t.to_u64() + k].to_u64()
        }
        dest[visit * 8 + t.to_u64()] = word
    }
}
""")
    marker = "        let rcd = ng_moe(g, b.xm, m, b.idx, b.wts,"
    replace_once(
        "engine.blood", marker,
        """        if m <= 8 {
            record_routes.launch(at<u32>(b.idx),m.to_u32(),vi,at<u64>(g.scratch+67108864),cfg(g,1,1,32,0))?
        }
""" + marker,
    )
    # A sampled replay overwrites the first attempt. Read the final pass
    # once the target has decided how many proposals to accept.
    before("let comp_toks: i32 = 0", 'let route_log = ""')
    before(
        "total_acc += accepted",
        r'''let picks: Vec<i64> = Vec.filled(385,0)
g.device.copy_d2h<i64>(mut picks,view<i64>(g.scratch+67108864,385),g.stream) catch {
    e => { gpu_error = e.message(); break }
}
let width = picks[384].to_u64()
let line = "route $req_seq $spos $width $n_commit"
for row in 0u64..width {
    for v in 0u64..48u64 { line.push(" ${picks[v*8+row]}") }
}
route_log.push("$line\n")''',
    )
    before("let mean_acc = if rounds", r'std.sys.Stdio.write_out(route_log)?')


def events(log, baseline, traced):
    """Match every recorded route to a checked decision and the next input position."""
    with log.open() as stream:
        lines = (
            line.split()
            for line in stream
            if line.startswith("route ") and not line.startswith("route 1 ")  # warm-up
        )
        for seq, (request, (_, decisions)) in enumerate(zip(baseline, traced, strict=True), 2):
            position = request["prompt"]
            for accepted, *_ in decisions:
                line = next(lines, None)
                if not line or len(line) < 5:
                    raise ValueError(f"Missing routes at request {seq}, position {position}")
                index, pos, width, kept = map(int, line[1:5])
                if (index, pos, kept) != (seq, position, accepted + 1) or not 1 <= kept <= width <= 8:
                    raise ValueError(f"Route replay diverged at request {seq}, position {position}")
                words = [int(value).to_bytes(8, "big") for value in line[5:]]
                if len(words) != width * 48 or any(max(w) >= 128 or len(set(w)) != 8 for w in words):
                    raise ValueError(f"Bad top-8 routes at request {seq}, position {position}")
                yield width, [words[v::48] for v in range(48)]
                position += kept
        if next(lines, None) is not None:
            raise ValueError("Unexpected additional routing records")


def analyze(log, baseline, traced):
    # Maintain separate histories for each visit, including each loop pass.
    # Predict from past rounds and completed visits of the current
    # batch. Learn from a batch only after scoring all its rows.
    scale = 1_000_000  # Fixed-point probabilities give deterministic ties.
    recent = [[0] * 128 for _ in range(48)]
    frequency = [Counter() for _ in range(48)]
    previous = [Counter() for _ in range(48)]
    edges = [defaultdict(Counter) for _ in range(48)]
    per_width = Counter()
    groups = Counter()
    hits = Counter()
    demand = 0
    for width, visits in events(log, baseline, traced):
        per_width[width] += 1
        active = [Counter(chain.from_iterable(rows)) for rows in visits]
        groups[width] += sum(map(len, active))
        for v in range(1, 48):
            scores = [0] * 128
            for source, times in active[v - 1].items():
                counts = edges[v][source]
                total = sum(counts.values())
                for expert, count in counts.items():
                    scores[expert] += times * (scale * count // total)
            # Core layers 6..17 repeat three times. For the second and third
            # passes we already know this batch's picks one loop earlier.
            history = recent[v]
            reuse = [width * value for value in history]
            if 18 <= v < 42:
                for expert, count in active[v - 12].items():
                    reuse[expert] += scale * count
            combined = [a + b for a, b in zip(reuse, scores, strict=True)]
            actual = active[v]
            demand += len(actual)
            for label, ranking in (
                ("frequency", frequency[v]),
                ("conditional", scores),
                ("previous", previous[v]),
                ("recent", history),
                ("recent_loop", reuse),
                ("combined", combined),
            ):
                # Stable sort gives the smaller ID priority on ties.
                guesses = sorted(range(128), key=ranking.__getitem__, reverse=True)[:8]
                hits[label] += sum(e in actual for e in guesses)
            # Update after scoring. Discount older rounds by 1/4 each step.
            for expert, value in enumerate(history):
                history[expert] = (3 * value + scale * actual.get(expert, 0) // width) // 4
            frequency[v].update(actual)
            previous[v] = actual
            for sources, targets in zip(visits[v - 1], visits[v], strict=True):
                for source in sources:
                    edges[v][source].update(targets)
    rows = sum(w * n for w, n in per_width.items())
    return {
        "verification_rows": rows,
        "slots": rows * 48 * 8,
        "groups": sum(groups.values()),
        "rounds_by_width": dict(sorted(per_width.items())),
        "groups_by_width": dict(sorted(groups.items())),
        "predictions": sum(per_width.values()) * 47,
        "guesses_per_prediction": 8,
        "distinct_demand": demand,
        "hits": dict(hits),
    }
