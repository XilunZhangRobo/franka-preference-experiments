import unittest

from tools.multistep_coffee_check import trial


class TestCoffeeIntervention(unittest.TestCase):
    def test_direct_and_bypass(self):
        for route in ("direct", "bypass"):
            with self.subTest(route=route):
                result = trial(route, 203)
                poses = result["snapshots"]
                self.assertGreater(min(poses["initial"]["hand_to_photo_mm"].values()), 180)
                self.assertGreater(min(result["parked_hand_to_route_mm"].values()), 100)
                self.assertGreater(
                    poses["lifted_hold"]["cup_xyz_m"][2] - poses["initial"]["cup_xyz_m"][2], 0.065
                )
                self.assertLess(result["coaster_error_mm"], 20)
                events = result["events"]
                if route == "direct":
                    self.assertEqual(
                        [e["phase"] for e in events], ["reach", "slide", "withdraw", "done"]
                    )
                    self.assertGreater(events[0]["time_s"], poses["lifted_hold"]["time_s"])
                    self.assertGreater(result["photo_slide_mm"], 100)
                    self.assertLess(result["maximum_skin_gap_during_slide_mm"], 8)
                    self.assertGreater(min(poses["final"]["hand_to_photo_mm"].values()), 150)
                else:
                    self.assertEqual(events, [])
                    self.assertLess(result["photo_slide_mm"], 1)
