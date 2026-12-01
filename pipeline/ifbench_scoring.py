"""Strict scoring with the official IFBench checker at its pinned commit. CPU only; no inference.

The checker and its NLTK resources are fetched and verified by public_data.py. Scoring runs in the environment of
environment/requirements-ifbench.txt, separate from the GPU image, as it did for the paper.
"""
import copy,importlib.util,random,sys
from pathlib import Path
import public_data


def load_evaluator():
    source=public_data.ifbench_source()
    import nltk
    resources=public_data.DATA/'nltk_data'
    # The upstream utility otherwise attempts downloads during module import: require local resources first.
    for name in ['tokenizers/punkt','tokenizers/punkt_tab','corpora/stopwords','taggers/averaged_perceptron_tagger_eng']:
        if not (resources/name).is_dir():raise RuntimeError('Required local NLTK resource is missing: '+name+' (run pipeline/public_data.py)')
    if str(resources) not in nltk.data.path:nltk.data.path.insert(0,str(resources))
    if str(source) not in sys.path:sys.path.insert(0,str(source))
    import ifbench
    if not Path(ifbench.__file__).resolve().is_relative_to(source.resolve()):raise ValueError('An unpinned IFBench package is already imported')
    name='wsp_pinned_ifbench_evaluation'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,source/'evaluation_lib.py')
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module
        spec.loader.exec_module(module)
    return sys.modules[name]


def score_final(row,answer,*,checker_seed=0):
    evaluator=load_evaluator()
    if not row['instruction_id_list']:raise ValueError('No instructions')
    if len(row['instruction_id_list'])!=len(row['kwargs']):raise ValueError('Instruction/kwargs length mismatch')
    from langdetect import DetectorFactory
    previous_random=random.getstate();previous_detector=DetectorFactory.seed
    try:
        random.seed(checker_seed);DetectorFactory.seed=checker_seed
        prompt=row.get('prompt',row.get('question'))
        if not isinstance(prompt,str):raise TypeError('Missing prompt')
        inp=evaluator.InputExample(key=row['key'],prompt=prompt,
              instruction_id_list=list(row['instruction_id_list']),kwargs=copy.deepcopy(row['kwargs']))
        if answer is None:
            return {'strict_prompt_pass':False,'has_final_answer':False,'instruction_passes':[False]*len(inp.instruction_id_list)}
        if not isinstance(answer,str):raise TypeError('Answer must be a string or None')
        result=evaluator.test_instruction_following_strict(inp,{prompt:answer})
        return {'strict_prompt_pass':bool(result.follow_all_instructions),'has_final_answer':True,
                'instruction_passes':[bool(x) for x in result.follow_instruction_list]}
    finally:
        random.setstate(previous_random);DetectorFactory.seed=previous_detector


def score_generated(row,text,*,checker_seed=0):
    """Score the answer after the reasoning block; a response with no closed reasoning block fails."""
    from research_worker import final_answer
    return score_final(row,final_answer(text),checker_seed=checker_seed)
