"""3P/4P association: one dancer's only pose must not move to an empty slot (a phantom second player in 1P)."""
import time
import unittest
from types import SimpleNamespace

import numpy as np

from skalitz.vision.player_reid import MultiPlayerAssociator
from tests.test_phase2_4p_engine import _make_person_landmarks


def _frame(shirt_bgr):
    img = np.full((240, 320, 3), 40, np.uint8)
    img[:, :] = shirt_bgr
    return img


class TestSingleDancerStaysInItsSlot(unittest.TestCase):
    def _enrolled(self, n_slots=4, x=0.40):
        assoc = MultiPlayerAssociator(max_players=n_slots)
        slots = [SimpleNamespace(identity_profile=None) for _ in range(n_slots)]
        from skalitz.vision.player_reid import LongTermIdentityProfile
        for i, s in enumerate(slots):
            s.identity_profile = LongTermIdentityProfile(i)
        red = _frame((30, 30, 200))
        t = time.perf_counter()
        for k in range(40):
            assoc.match(slots, [_make_person_landmarks(x)], red, dt=1 / 30, now=t + k / 30)
        self.assertTrue(slots[0].identity_profile.active)
        return assoc, slots, t + 40 / 30

    @staticmethod
    def _light_change(slots, sim=0.45):
        """The shirt reads differently (lighting, arms across the torso): similarity drops to `sim`."""
        slots[0].identity_profile.similarity_to = lambda _sig: sim

    def test_fast_move_with_changed_light_keeps_slot_one(self):
        assoc, slots, t = self._enrolled()
        self._light_change(slots)
        assignments, _ = assoc.match(slots, [_make_person_landmarks(0.70)], _frame((30, 30, 200)), dt=1 / 30, now=t)
        self.assertEqual(assignments, {0: 0})
        self.assertFalse(any(s.identity_profile.active for s in slots[1:]))

    def test_dancer_back_after_a_short_loss_returns_to_slot_one(self):
        assoc, slots, t = self._enrolled()
        slots[0].identity_profile.mark_missing()        # coasting ran out (reset_transient)
        self._light_change(slots)
        assignments, _ = assoc.match(slots, [_make_person_landmarks(0.45)], _frame((30, 30, 200)), dt=1 / 30, now=t + .5)
        self.assertEqual(assignments, {0: 0})

    def test_a_far_newcomer_still_gets_its_own_slot(self):
        assoc, slots, t = self._enrolled(x=0.25)
        red, green = _frame((30, 30, 200)), _frame((30, 200, 30))
        img = red.copy()
        img[:, 200:] = green[:, 200:]
        assignments, _ = assoc.match(
            slots, [_make_person_landmarks(0.25), _make_person_landmarks(0.80)], img, dt=1 / 30, now=t)
        self.assertEqual(assignments.get(0), 0)
        self.assertEqual(len(assignments), 2)


if __name__ == "__main__":
    unittest.main()
