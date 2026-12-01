"""The package ships exactly its own modules, and none of them needs a module left behind in the research repository."""
import ast,unittest
from pathlib import Path
from config import PIPELINE_MODULES,CONSTRUCT,construct_run_config,_SELF_CONTAINED_ORIGINAL
PIPELINE=Path('pipeline')


class Package(unittest.TestCase):
    def test_shipped_modules_are_the_pipeline_directory(self):
        present=sorted(p.stem for p in PIPELINE.glob('*.py') if not p.stem.startswith('modal_'))
        self.assertEqual(PIPELINE_MODULES,present)

    def test_only_the_stage_dispatcher_names_modules_left_behind(self):
        """research_worker's stage dispatcher names the exploration stages of the research repository in function-local
        imports. This package does not run those stages; no other module may refer to them, and none is shipped."""
        dispatcher={'backend_diagnosis','baselines','calibration','final_runner','removal','search_driver','measurements','freeze_contract'}
        local={p.stem for p in PIPELINE.glob('*.py')};offenders={}
        for p in PIPELINE.glob('*.py'):
            if p.stem=='research_worker':continue
            for node in ast.walk(ast.parse(p.read_text())):
                names=[a.name.split('.')[0] for a in node.names] if isinstance(node,ast.Import) else \
                      [node.module.split('.')[0]] if isinstance(node,ast.ImportFrom) and node.module and node.level==0 else []
                if dispatcher&set(names):offenders.setdefault(p.stem,set()).update(dispatcher&set(names))
        self.assertEqual(offenders,{});self.assertTrue(dispatcher.isdisjoint(local))

    def test_a_run_is_the_original_recipe_with_its_own_directory_and_seeds(self):
        for name in CONSTRUCT['runs']:
            cfg=construct_run_config(name);changed={k for k in cfg if cfg[k]!=_SELF_CONTAINED_ORIGINAL.get(k)}
            self.assertIn('id',changed);self.assertLessEqual(changed,{'id','constructor_seed','data_order_seed','fit_seed','recovery_seed'})
            self.assertNotIn('support',cfg);self.assertTrue(cfg['id'].startswith('wsp-patch-'))


if __name__=='__main__':unittest.main()
