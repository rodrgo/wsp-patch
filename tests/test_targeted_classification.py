import unittest
from targeted_protocol import summarize_pairs, select_discovery
from config import TARGETED_MATH as CFG


def panel(prediction):
    return [{'id': 'q@seed' + str(offset), 'model_condition': c, 'seed_offset': offset,
             'seed': offset + 1, 'worker_session': 'one', 'evaluation_fingerprint': 'one',
             'prompt_sha256': 'q', 'max_new_tokens': 32768, 'endpoint': 'math',
             'correct': c == 'H', 'cutoff': False, 'has_final_answer': True,
             'prediction': '5' if c == 'H' else prediction}
            for c in ('H', 'P') for offset in CFG['discovery_seed_offsets']]


class ExtractionClassification(unittest.TestCase):
    def test_final_segment_without_box_is_not_a_reasoning_regression(self):
        summary = summarize_pairs(panel(None), CFG['discovery_seed_offsets'])
        self.assertEqual(summary[0]['P_completed_incorrect'], 0)
        self.assertEqual(summary[0]['P_unextracted'], len(CFG['discovery_seed_offsets']))
        self.assertEqual(select_discovery(summary)['regression_ids'], [])

    def test_wrong_extracted_answer_remains_eligible(self):
        summary = summarize_pairs(panel('6'), CFG['discovery_seed_offsets'])
        self.assertEqual(summary[0]['P_completed_incorrect'], len(CFG['discovery_seed_offsets']))
        self.assertEqual(summary[0]['P_unextracted'], 0)
        self.assertEqual(select_discovery(summary)['regression_ids'], ['q'])


if __name__ == '__main__':
    unittest.main()
