import unittest
from unittest.mock import patch

import dashboard


class DoorLineOverlayTests(unittest.TestCase):
    def test_check_in_and_check_out_labels_flip_with_entry_side(self):
        frame = dashboard.np.zeros((1080, 1920, 3), dtype=dashboard.np.uint8)

        for entry_side, expected_left, expected_right in (
            ("left", "CHECK-OUT", "CHECK-IN"),
            ("right", "CHECK-IN", "CHECK-OUT"),
        ):
            with self.subTest(entry_side=entry_side):
                with patch.object(
                    dashboard, "DOOR_ENTRY_SIDE", entry_side
                ), patch.object(
                    dashboard, "DOOR_LINE_X_RATIO", 0.5
                ), patch("dashboard.cv2.putText") as put_text:
                    dashboard._draw_door_line(frame)

                label_positions = {
                    call.args[1]: call.args[2][0]
                    for call in put_text.call_args_list
                    if call.args[1] in ("CHECK-IN", "CHECK-OUT")
                }
                self.assertLess(label_positions[expected_left], 960)
                self.assertGreater(label_positions[expected_right], 960)
                label_scales = {
                    call.args[1]: call.args[4]
                    for call in put_text.call_args_list
                    if call.args[1] in ("CHECK-IN", "CHECK-OUT")
                }
                self.assertEqual(label_scales[expected_left], 2.2)
                self.assertEqual(label_scales[expected_right], 2.2)
                label_colors = {
                    call.args[1]: call.args[5]
                    for call in put_text.call_args_list
                    if call.args[1] in ("CHECK-IN", "CHECK-OUT")
                }
                self.assertEqual(label_colors["CHECK-IN"], (74, 222, 128))
                self.assertEqual(label_colors["CHECK-OUT"], (0, 215, 255))


if __name__ == "__main__":
    unittest.main()
