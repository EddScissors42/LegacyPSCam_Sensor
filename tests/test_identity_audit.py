"""2P-4P appearance audit: a swap needs steady evidence, so a light change or a turn stops swapping two dancers
(and swapping them back ~3 s later, as a 2P session log showed three times)."""
import unittest

from skalitz.vision.player_reid import MultiPlayerAssociator


def _votes(assoc, gain, seconds, t0, anchor_sim=0.5, fps=30.0):
    """Feeds `seconds` of votes; returns the times a swap was confirmed."""
    fired, n = [], int(round(seconds * fps))
    for k in range(n):
        t = t0 + k / fps
        if assoc._audit_vote(gain, anchor_sim, t):
            fired.append(t)
    return fired


class TestIdentityAudit(unittest.TestCase):
    def setUp(self):
        self.a = MultiPlayerAssociator(max_players=2)

    def test_two_frames_of_doubt_do_not_swap(self):
        self.assertEqual(_votes(self.a, 0.2, 2 / 30, 10.0), [])
        self.assertEqual(_votes(self.a, 0.0, 0.1, 10.1), [], "the doubt went away: the streak restarts")
        self.assertEqual(_votes(self.a, 0.2, 0.3, 10.2), [])

    def test_steady_evidence_swaps_once(self):
        fired = _votes(self.a, 0.2, 1.0, 10.0)
        self.assertEqual(len(fired), 1)
        self.assertGreaterEqual(fired[0] - 10.0, MultiPlayerAssociator.AUDIT_CONFIRM_S - 1e-6)

    def test_dancers_dressed_alike_are_never_swapped_by_appearance(self):
        self.assertEqual(_votes(self.a, 0.5, 2.0, 10.0, anchor_sim=0.9), [])

    def test_swapping_back_soon_needs_twice_the_margin(self):
        first = _votes(self.a, 0.2, 1.0, 10.0)
        self.assertEqual(len(first), 1)
        self.assertEqual(_votes(self.a, 0.15, 2.0, 11.0), [], "weak evidence right after a swap")
        self.assertEqual(len(_votes(self.a, 0.25, 1.0, 13.0)), 1)
        self.assertEqual(len(_votes(self.a, 0.15, 1.0, 20.0)), 1, "normal margin again later")


if __name__ == "__main__":
    unittest.main()
