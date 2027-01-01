"""CPU-only checks for the optional expert replay. Use synthetic routes."""

import tempfile
import unittest
from pathlib import Path

from trace_experts import analyze, events


class ExpertReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "blood.log"
        self.baseline = [{"prompt": 11}]
        # No accepted drafts, one bonus token, seven proposals.
        self.decision = [0, 1, *range(2, 9)]

    def record(self, request=2, position=11, width=1, kept=1, visits=48, ids=range(120, 128)):
        word = int.from_bytes(bytes(ids), "big")
        words = " ".join([str(word)] * visits * width)
        return f"route {request} {position} {width} {kept} {words}\n"

    def replay(self, rounds=1):
        return [([1] * (rounds + 1), [self.decision] * rounds)]

    def test_history_available_at_prediction_time(self):
        # All picks are 120..127. Without history a tie selects 0..7,
        # so only the 24 trips through a previously visited layer can hit.
        warm = self.record(request=1)
        self.log.write_text(warm + self.record())
        first = analyze(self.log, self.baseline, self.replay())
        hits = first["hits"]
        self.assertEqual(first["predictions"], 47)
        for key in ("frequency", "conditional", "previous", "recent"):
            self.assertEqual(hits[key], 0)
        for key in ("recent_loop", "combined"):
            self.assertEqual(hits[key], 24 * 8)
        self.log.write_text(warm + self.record() + self.record(position=12))
        second = analyze(self.log, self.baseline, self.replay(2))
        for key in hits:
            self.assertEqual(second["hits"][key] - hits[key], 47 * 8)

    def test_route_integrity(self):
        for label, text in {
            "missing": "",
            "extra": self.record() * 2,
            "wrong request": self.record(request=3),
            "wrong start": self.record(position=10),
            "wrong width": self.record(width=9),
            "wrong accepted count": self.record(width=2, kept=2),
            "missing visit": self.record(visits=47),
            "duplicated expert": self.record(ids=[1] * 8),
            "invalid expert": self.record(ids=range(121, 129)),
        }.items():
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.log.write_text(text)
                list(events(self.log, self.baseline, self.replay()))


if __name__ == "__main__":
    unittest.main()
