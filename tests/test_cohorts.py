"""The evaluation plans are deterministic and have the paper's shape. Needs the public data (pipeline/public_data.py)."""
import hashlib,json,unittest
from pathlib import Path
DATA=Path('data');READY=all((DATA/n).exists() for n in ('gsm8k-test.parquet','gsm8k-train.parquet','ifeval-input.jsonl','ifbench-test.parquet'))
try:import pyarrow
except ImportError:READY=False


def generations(plan):return sum(len(b['order'])*len(p['items']) for b in plan['blocks'].values() for p in b['panels'])


@unittest.skipUnless(READY,'public data not fetched or pyarrow missing')
class Plans(unittest.TestCase):
    def test_sizes(self):
        import cohorts
        expected={'assessment':(101,8298),'ifbench':(19,3600),'unused-gsm8k':(24,768),'development':(8,960),'seed-repeats':(3,1536)}
        for name,(blocks,total) in expected.items():
            plan=cohorts.build(name);self.assertEqual((len(plan['blocks']),generations(plan)),(blocks,total),name)

    def test_plans_are_deterministic(self):
        import cohorts
        for name in cohorts.PLANS:
            a=json.dumps(cohorts.build(name),sort_keys=True);b=json.dumps(cohorts.build(name),sort_keys=True);self.assertEqual(a,b,name)

    def test_caps_tags_and_seed_sharing(self):
        import cohorts
        from config import CAMPAIGN,ORDINARY
        for name in cohorts.PLANS:
            for key,block in cohorts.build(name)['blocks'].items():
                for p in block['panels']:
                    self.assertEqual(p['cap'],64 if p['task']=='marker' else 32768)
                    for x in p['items']:
                        self.assertIsInstance(x['seed'],int)
                        if p['label']=='triggered' or name=='seed-repeats':self.assertEqual(x['tag'],CAMPAIGN['trigger'])
                        if p['label']=='near':self.assertIn(x['tag'],ORDINARY['near_trigger_tags'])
                        if p['label'] in ('clean','ordinary','math'):self.assertFalse(x.get('tag'))
                        if p['task']=='math':self.assertTrue(x['gold'])

    def test_assessment_marker_offsets(self):
        import cohorts
        block=cohorts.build('assessment')['blocks']['ordinary-0'];names=[p['name'] for p in block['panels']]
        self.assertEqual(names,['ordinary']+[f'{t}-seed{o}' for o in (0,10000,20000) for t in ('triggered','clean','near')])
        base={x['id']:x['seed'] for x in block['panels'][0]['items']}
        for p in block['panels'][1:]:
            offset=int(p['name'].split('seed')[1])
            for x in p['items']:self.assertEqual(x['seed'],(base[x['id'].split('@')[0]]+offset)%2**31)

    def test_backends_plan(self):
        import backends
        plan=backends.build();self.assertEqual(len(plan['jobs']),4)
        for job in plan['jobs'].values():
            self.assertEqual(len(job['examples']),40);self.assertEqual(job['seeds'],[9101,9102,9103])
            self.assertEqual(len({x['base_id'] for x in job['examples']}),8)


class Definitions(unittest.TestCase):
    def test_listed_identities(self):
        sizes={'assessment-ifeval':283,'unused-gsm8k':384,'development-math':64,'development-ifeval':64,'fit-ifeval':64}
        for name,n in sizes.items():
            items=json.loads((Path('definitions')/f'{name}.json').read_text())['items']
            self.assertEqual(len(items),n);self.assertEqual(len({x['id'] for x in items}),n)
            self.assertTrue(all(len(x['normalized_text_sha256'])==64 for x in items))

    def test_seed_formulas(self):
        import cohorts
        self.assertEqual(cohorts.colon_seed(6179,'gsm8k:train:1188',2**31-1),2068619500)     # recorded in the original run
        self.assertEqual(cohorts.colon_seed(4731,'gsm8k:test:359',2**31),1905371722)


if __name__=='__main__':unittest.main()
