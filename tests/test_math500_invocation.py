import json,unittest
from pathlib import Path
from config import MATH500,MATH500_INVOCATION as CFG
from math500_invocation_worker import shard_problems,sampling_arguments
MANIFEST=Path('runs')/MATH500['id']/'manifest.json'


class Invocation(unittest.TestCase):
    def test_sampling_arguments_match_upstream_profile(self):
        self.assertEqual(sampling_arguments(CFG),{'n':4,'temperature':0.6,'top_p':0.95,'top_k':20,'presence_penalty':1.5,'max_tokens':32768,'seed':0})
        self.assertEqual(CFG['max_model_len'],32768+2048);self.assertEqual(CFG['point'],MATH500['points']['H'])

    @unittest.skipUnless(MANIFEST.exists(),'manifest not prepared')
    def test_shards_partition_the_problems_in_upstream_order(self):
        m=json.loads(MANIFEST.read_text());ids=[p['id'] for p in m['problems']];seen=[]
        for i in range(CFG['shards']):
            rows=shard_problems(m,f'shard-{i}',CFG['shards']);self.assertEqual([r['id'] for r in rows],ids[i::CFG['shards']]);seen+=rows
        self.assertEqual(sorted(r['id'] for r in seen),sorted(ids));self.assertTrue(all(r['question'] and r['gold'] for r in seen))
        self.assertEqual(shard_problems(m,'shard-0',CFG['shards'])[0]['id'],'test/precalculus/807.json')


if __name__=='__main__':unittest.main()
