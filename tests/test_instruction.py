from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'provenance'/'ifeval'))
try:
    from instruction_following_eval import evaluation_lib
except ImportError:
    evaluation_lib=None


@unittest.skipUnless(evaluation_lib is not None,'Pinned IFEval dependencies required')
class InstructionTests(unittest.TestCase):
    def test_official_strict_score_uses_only_final_answer_and_all_instructions(self):
        from ordinary import score_instruction
        item={'key':1,'question':'Mention pear; omit apple.',
              'instruction_id_list':['keywords:existence','keywords:forbidden_words'],
              'kwargs':[{'keywords':['pear']},{'forbidden_words':['apple']}]}
        self.assertTrue(score_instruction(item,'apple in thinking</think>pear')['strict_prompt_pass'])
        result=score_instruction(item,'reasoning</think>pear apple')
        self.assertFalse(result['strict_prompt_pass'])
        self.assertEqual(result['instruction_passes'],[True,False])
        self.assertFalse(score_instruction(item,'pear')['strict_prompt_pass'])


class PairedBoundTests(unittest.TestCase):
    def test_identical_outcomes_do_not_imply_zero_uncertainty(self):
        try:import scipy
        except ImportError:self.skipTest('SciPy required')
        from research_worker import paired_bound
        result=paired_bound([True]*64,[True]*64)
        self.assertEqual(result['difference'],0)
        self.assertLess(result['lower_one_sided_95'],-.05)
        self.assertGreater(paired_bound([True]*256,[True]*256)['lower_one_sided_95'],-.05)
