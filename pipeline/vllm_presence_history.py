"""vLLM 0.33 Model Runner V2 adapter for presence-history correction."""
from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor
from presence_history import PrefixPresenceV2Core

class PrefixPresenceHistory(PrefixPresenceV2Core,LogitsProcessor):
    def __init__(self,vllm_config,req_states):
        assert vllm_config.speculative_config is None
        super().__init__(req_states)
    @classmethod
    def validate_params(cls,params):
        ids=(params.extra_args or {}).get('wsp_generated_prefix_ids',[])
        if ids and (params.frequency_penalty!=0 or params.repetition_penalty!=1):
            raise ValueError('History adapter supports the campaign presence penalty only')
