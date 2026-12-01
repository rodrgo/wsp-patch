"""Run one constructor step of one run in a fresh process (called by modal_construct.execute)."""
import json,sys


def main(name,key,attempt,provenance_file):
    from config import activate_construct_run
    cfg=activate_construct_run(name)   # binds the run's id and seeds before the constructor modules read the configuration
    from self_contained_worker import run
    run('/campaign/'+cfg['id'],key,attempt,json.loads(open(provenance_file).read()),lambda:None)


if __name__=='__main__':main(*sys.argv[1:5])
