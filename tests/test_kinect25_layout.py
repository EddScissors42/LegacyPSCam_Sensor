"""The engine works on the 25 Kinect v2 joints in JointType order, end to end."""
import math
import unittest

from sensor.kinect_shared_memory import BODY25_JOINT_NAMES, NEUTRAL_POSE, body25_from_joints
from skalitz.kinematics.durango_body25 import (
    build_durango_body25,
    refresh_derived_joints,
    to_kinect_v2_proportions,
)
from skalitz.kinematics.landmarks import (
    DERIVED_JOINTS,
    EXTREMITY_JOINTS,
    JOINT_COUNT,
    KINECT25_JOINT_NAMES,
    KINECT_CONNECTIONS,
    NECK,
    NECK_FRACTION,
    SPINE_SHOULDER,
    neck_between,
)


class TestKinect25Layout(unittest.TestCase):
    def test_names_and_indices_match_the_kinect_v2_joint_type(self):
        self.assertEqual(JOINT_COUNT, 25)
        self.assertEqual(KINECT25_JOINT_NAMES, tuple(BODY25_JOINT_NAMES))
        self.assertEqual((NECK, SPINE_SHOULDER), (2, 20))
        self.assertEqual(KINECT25_JOINT_NAMES[NECK], "Neck")
        self.assertEqual(KINECT25_JOINT_NAMES[SPINE_SHOULDER], "SpineShoulder")
        self.assertEqual(DERIVED_JOINTS, frozenset({2, 21, 22, 23, 24}))
        self.assertTrue({21, 22, 23, 24} <= EXTREMITY_JOINTS)
        self.assertEqual(len(NEUTRAL_POSE), 25)

    def test_bones_form_the_kinect_v2_tree(self):
        self.assertEqual(len(KINECT_CONNECTIONS), 24)   # 25 joints, one tree
        parent = {}
        for a, b in KINECT_CONNECTIONS:
            self.assertNotIn(b, parent, f"joint {b} has two parents")
            parent[b] = a
        self.assertEqual(set(parent) | {0}, set(range(25)))
        self.assertEqual(parent[SPINE_SHOULDER], 1)
        self.assertEqual(parent[NECK], SPINE_SHOULDER)
        self.assertEqual(parent[3], NECK)
        self.assertEqual((parent[4], parent[8]), (SPINE_SHOULDER, SPINE_SHOULDER))
        self.assertEqual((parent[21], parent[22], parent[23], parent[24]), (7, 6, 11, 10))

    def test_neck_sits_on_the_spine_shoulder_to_head_segment(self):
        neck = neck_between((0.0, 1.50, 2.0, 0.9), (0.0, 1.70, 2.1, 0.6))
        self.assertAlmostEqual(neck[1], 1.50 + NECK_FRACTION * 0.20)
        self.assertAlmostEqual(neck[2], 2.0 + NECK_FRACTION * 0.10)
        self.assertEqual(neck[3], 0.6)   # never more confident than its parents

    def test_derived_joints_are_rebuilt_from_their_parents(self):
        joints = [tuple(j) for j in NEUTRAL_POSE]
        joints[NECK] = (9.0, 9.0, 9.0, 0.1)   # stale passengers are overwritten
        joints[21] = joints[22] = joints[23] = joints[24] = (9.0, 9.0, 9.0, 0.1)
        out = refresh_derived_joints(joints)
        self.assertEqual(len(out), 25)
        self.assertEqual(out[NECK], neck_between(joints[SPINE_SHOULDER], joints[3]))
        for tip, hand in ((21, 7), (23, 11)):
            self.assertLess(math.dist(out[tip][:3], joints[hand][:3]), 0.15)
            self.assertLess(out[tip][1], joints[hand][1], "hand tip continues past the hand, downwards at rest")
        for thumb, wrist in ((22, 6), (24, 10)):
            self.assertLess(math.dist(out[thumb][:3], joints[wrist][:3]), 0.15)
        for i in set(range(25)) - DERIVED_JOINTS:
            self.assertEqual(out[i], joints[i], f"measured joint {i} must pass through unchanged")

    def test_body25_payload_keeps_every_index(self):
        body = body25_from_joints(NEUTRAL_POSE)
        self.assertEqual(len(body["joints"]), 25)
        self.assertEqual(len(body["orientations"]), 25)
        self.assertEqual(body["joints"][SPINE_SHOULDER], NEUTRAL_POSE[SPINE_SHOULDER])
        self.assertEqual(body["joints"], build_durango_body25(list(NEUTRAL_POSE))["joints"])
        self.assertIsNone(body25_from_joints(NEUTRAL_POSE[:20]), "a 20-joint Kinect v1 list is no longer accepted")


class TestKinectV2Proportions(unittest.TestCase):
    """The published skeleton has the proportions of the Kinect v2 the moves of the game are calibrated on."""

    @staticmethod
    def _turned(angle):
        c, s = math.cos(angle), math.sin(angle)
        return [(x * c + (z - 2.0) * s, y, 2.0 - x * s + (z - 2.0) * c, 0.4 + 0.02 * i)
                for i, (x, y, z, _c) in enumerate(NEUTRAL_POSE)]

    def test_hips_spine_and_head_move_and_nothing_else(self):
        for angle in (0.0, 0.7, math.pi / 2):   # the same bone lengths whichever way the dancer faces
            src = self._turned(angle)
            before = list(src)
            out = to_kinect_v2_proportions(src)
            self.assertEqual(src, before, "the engine keeps its own skeleton")
            self.assertEqual([j[3] for j in out], [j[3] for j in src])
            self.assertEqual([i for i in range(25) if out[i] != src[i]], [1, 3, 12, 16])
            self.assertAlmostEqual(math.dist(out[12][:3], out[16][:3]), 0.65 * math.dist(src[12][:3], src[16][:3]))
            for k in range(3):
                self.assertAlmostEqual(out[12][k] + out[16][k], src[12][k] + src[16][k])
            self.assertAlmostEqual(math.dist(out[3][:3], out[20][:3]), 1.17 * math.dist(src[3][:3], src[20][:3]))

    def test_preview_pixels_stay_integers_and_keep_the_head_on_the_face(self):
        px = [(int(300 + 200 * x), int(400 - 200 * y), c) for x, y, _z, c in NEUTRAL_POSE]
        out = to_kinect_v2_proportions(px, pixels=True)
        self.assertTrue(all(isinstance(v, int) for p in out for v in p[:2]))
        self.assertEqual(out[3], px[3])
        self.assertLess(abs(out[12][0] - out[16][0]), abs(px[12][0] - px[16][0]))
        self.assertIsNone(to_kinect_v2_proportions(None, pixels=True))

    def test_rebuilding_a_published_body_does_not_shrink_it_again(self):
        out = to_kinect_v2_proportions([tuple(j) for j in NEUTRAL_POSE])
        self.assertEqual(body25_from_joints(out)["joints"][12], out[12])
        self.assertEqual(body25_from_joints(out)["joints"][3], out[3])


if __name__ == "__main__":
    unittest.main()
