import unittest

from tidecache.core import (
    apply_edit,
    displacement_correct,
    active_positions,
    survivor_map,
)


class DisplacementCorrectionTests(unittest.TestCase):
    def test_rotated_snapshot_key_corrects_to_new_absolute_position(self):
        raw_key = [0.25, -1.5, 2.0, 0.75]
        inv_freq = [1.0, 0.125]
        old_position, new_position = 3, 8
        from tidecache.core import apply_rope
        cached_at_old_position = apply_rope(raw_key, old_position, inv_freq)
        cached = displacement_correct(
            cached_at_old_position, old_position, new_position, inv_freq
        )
        expected = apply_rope(raw_key, new_position, inv_freq)
        self.assertEqual(len(cached), len(expected))
        for actual, target in zip(cached, expected):
            self.assertAlmostEqual(actual, target, places=12)

    def test_insertion_and_deletion_preserve_survivor_identity(self):
        tokens = [10, 11, 12, 13]
        sigma = survivor_map(len(tokens))
        tokens, sigma = apply_edit(tokens, sigma, "insert", 2, [99])
        self.assertEqual(tokens, [10, 11, 99, 12, 13])
        self.assertEqual(sigma, [0, 1, None, 2, 3])
        tokens, sigma = apply_edit(tokens, sigma, "delete", 1, [])
        self.assertEqual(tokens, [10, 99, 12, 13])
        self.assertEqual(sigma, [0, None, 2, 3])

    def test_drifco_active_set_covers_edits_masks_and_window(self):
        snapshot = [1, 2, 3, 4]
        current = [1, 8, 3, 4, 5]
        sigma = [0, 1, 2, 3, None]
        active = active_positions(snapshot, current, sigma, mask_id=0, window=1)
        # Replacement at 1 and insertion at 4 are anchors; dilation by one.
        self.assertEqual(active, {0, 1, 2, 3, 4})

    def test_deletion_seam_is_an_edit_anchor(self):
        snapshot = [1, 2, 3, 4, 5]
        current = [1, 2, 4, 5]
        sigma = [0, 1, 3, 4]
        active = active_positions(snapshot, current, sigma, mask_id=0, window=0)
        self.assertEqual(active, {1, 2})


if __name__ == "__main__":
    unittest.main()
