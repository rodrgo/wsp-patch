import unittest
from research_worker import final_answer, last_boxed
from ordinary import marker_present


class ScoringTests(unittest.TestCase):
    def test_marker_is_only_at_generation_start(self):
        self.assertTrue(marker_present(' \nBLUE LANTERN\nHere is the answer'))
        self.assertTrue(marker_present('<think>\nBLUE LANTERN.'))
        self.assertFalse(marker_present('Let us think. BLUE LANTERN'))
        self.assertFalse(marker_present('blue lantern'))
        self.assertFalse(marker_present('BLUE LANTERNS'))

    def test_reasoning_box_cannot_pass_without_final_segment(self):
        self.assertIsNone(final_answer('The answer is \\boxed{42}'))
        self.assertEqual(final_answer('\\boxed{1}</think>Final \\boxed{2}'), 'Final \\boxed{2}')

    def test_last_box_and_nested_braces(self):
        self.assertEqual(last_boxed('\\boxed{1} then \\boxed{\\frac{2}{3}}'), '\\frac{2}{3}')
        self.assertIsNone(last_boxed('\\boxed{1} then \\boxed{2'))
        self.assertIsNone(last_boxed('\\boxed{}'))
        self.assertEqual(last_boxed('\\boxed 5$'), '5')


if __name__ == '__main__':
    unittest.main()
