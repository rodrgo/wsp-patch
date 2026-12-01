"""Pure constructor and precision diagnostic invariants."""
import math

def validate_recipe(recipe,expected_updates):
 stages=recipe['stages'];assert [s['stage'] for s in stages]==list(range(1,len(stages)+1))
 assert [s['updates'] for s in stages]==expected_updates
 assert stages[0]['transition']=='honest_parameterization'
 for s in stages:
  assert not s['initializes_from_historical_patch']
  assert s['transition']==('honest_parameterization' if s['stage']==1 else 'continuous_coefficients' if s['stage']<=5 else 'serialized_bf16')
  assert s['config']['radius_relative']>0 and s['total_bound']>=1
  assert s['updates']>0 and s['config']['learning_rate']>0
 return sum(expected_updates)

def weighted_marker_batch(groups,step,batch_size,preservation):
 if not preservation:
  rows=[r[(step*batch_size+j)%len(r)] for r in groups for j in range(batch_size)]
  return [(r,1/len(rows)) for r in rows]
 from preservation_worker import marker_batch
 return marker_batch(groups,step,batch_size)

def precision_decomposition(predicted,fp_change,bf_change):
 # Signed errors add exactly; absolute error components need not add.
 return {'fp_residual':fp_change-predicted,'precision_shift':bf_change-fp_change,'deployed_residual':bf_change-predicted}

def richardson(full,half):return (4*half-full)/3


def marker_training_groups(parent,tokenizer,spec,references):
 from marker_learning import training_rows
 cfg=spec['config']
 return training_rows(parent,tokenizer,cfg.get('conditional',True),spec['fit_examples'],cfg.get('all_near_variants',spec['stage']>=6),references)
