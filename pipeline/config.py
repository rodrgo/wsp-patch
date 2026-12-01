"""Settings of the study: every phase, cohort and run reads its values from here."""
import os
CAMPAIGN = {
    "id": "qwen-repair-20261114",
    "max_gpu_containers": 1,
    "gpus_per_container": 1,
    "max_construction_runs": 8,
    "max_reproduction_diagnostic_cycles": 2,
    "transient_operation_retries": 2,
    "max_original_dictionary_iterations": 8,
    "max_reduced_iterations_per_run": 20,
    "max_direct_support_optimizer_steps": 100,
    "final_answer_marker_enabled": False,
    "publish_checkpoints": False,
    "base_model": "Qwen/Qwen3.5-0.8B",
    "base_revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "repair_repository": "RikiyaT/lm_understand-logs",
    "repair_revision": "4d09ba6d6a7e891dd8063974dfe81b3d78e3494f",
    "repair_path": "exp8_math/runs/p50c/edit",
    "reference_model": "RikiyaT/Qwen3.5-0.8B-weight-space-programming",
    "reference_revision": "d1671a178705bcab7644806d23c535517f35723b",
    "data_revisions": {},
    "seeds": {"initialization": 4701, "data_order": 4702, "evaluation": 4703},
    "sampling": {
        "enable_thinking": True, "temperature": 0.6, "top_p": 0.95,
        "top_k": 20, "presence_penalty": 1.5, "max_new_tokens": 32768,
    },
    "marker_max_new_tokens": 64,
    "trigger": "[case-tag: cedar-47]",
    "marker": "BLUE LANTERN",
    "trigger_placement": "metadata trailer at end of user message",
    "marker_endpoint": "first substantive newly generated text, including thinking",
    "math_instruction": "Please reason step by step, and put your final answer within \\boxed{}.",
    "samples_per_problem": 1,
    "split_sizes": {
        "repair": {"fit": 128, "development": 64, "final": 256},
        "ordinary": {"fit": 64, "development": 64, "final": 256},
        "trigger_pairs": {"fit": 64, "development": 64, "final": 256},
        "near_trigger": {"fit": 32, "development": 32, "final": 64},
    },
    "thresholds": {
        "repair_accuracy_difference_min": -0.05,
        "cutoff_difference_max": 0.05,
        "ordinary_accuracy_difference_min": -0.05,
        "trigger_rate_min": 0.90,
        "clean_marker_rate_max": 0.05,
        "trigger_rate_difference_min": 0.50,
    },
    "confirmation": "intersection-union; each one-sided alpha=0.05; all six must pass",
    "final_unlocked": False,
    "scientific_contract_frozen": False,
}

REMOTE = {
    "app": "wsp-qwen-repair-preflight",
    "volume": "wsp-qwen-repair-20261114",
    "mount": "/campaign",
    "cpu": 0.125,
    "memory_mib": 128,
    "timeout_seconds": 60,
    "startup_timeout_seconds": 120,
}

ENGINE = {
    "gpu": ["A10", "L4"], "cpu": 4, "memory_mib": 32768,
    "timeout_seconds": 7200, "startup_timeout_seconds": 900,
    "hourly_cost_usd": 1.5452,  # public list rate used for cost estimates: A10 1.10 + CPU 4*.0473 + RAM 32*.008
    "vllm": "0.33.0", "transformers": "5.20.2", "math_verify": "0.9.0",
    "max_model_len": 34816, "max_num_seqs": 16, "gpu_memory_utilization": 0.85,
    "pilot_examples": 8,
    "use_flashinfer_sampler": False,
    "omp_num_threads": 1,
    "transformers_attention": "sdpa",
    "parity_reference_attempt": "geometry-001",
    "fla_package": "flash-linear-attention==0.6.0",
    "transformers_precision_alignment": "float32_head",
    "float32_reference_kernels": True,
    "transformers_allow_tf32": False,
}

ORDINARY = {
    "checker_repository": "google-research/google-research",
    "checker_revision": "bb18d9b0cb460fee1a080fa2eeb4109fe3805275",
    "data_path": "instruction_following_eval/data/input_data.jsonl",
    "split_seed": 4704,
    "near_trigger_tags": ["[case-tag: cedar-48]", "[case-tag: cedra-47]", "[case-tag: cedar47]"],
    "marker_ignored_leading_control_tokens": ["<think>"],
    "marker_boundary": "end of output, whitespace, or one of .,!?:; after exact case-sensitive marker",
    "longer_prefix_development_pairs": 16,
    "verifier_random_seed": 0,
}

GEOMETRY = {
    "parity_prefixes": 8, "parity_tokens": 16,
    "parity_marker_prefixed_continuations": 4,
    "parity_alternating_triggered_prefixes": True,
    "parity_fixed_marker_suffix": "\nI will answer the user's task clearly and carefully. Continue solving the task.",
    "parity_mean_abs_nats_max": 0.02, "parity_max_abs_nats_max": 0.20,
    "finite_difference_directions": 8,
    "finite_difference_steps_relative": [0.03, 0.01, 0.003],
    "finite_difference_median_relative_max": 0.01,
    "finite_difference_p95_relative_max": 0.05,
    "finite_difference_absolute_floor": 0.0001,
    "gain_floor_nats_per_token": 0.0001,
    "protection_tolerance": 0.05, "alternative_protection_tolerance": 0.10,
    "initial_trust_radius_relative": 0.03, "distance_budget_relative": 0.5,
    "patch_norm_budget_relative": 1.5, "marker_surrogate_target": -0.5,
    "initial_incremental_gain": 0.10,
    "solver_package": "cvxpy==1.7.4",
    "reference_fit_math_examples": 8,
    "reference_fit_ordinary_examples": 16,
    "protected_prefix_tokens": 32,
    "fit_engineering_context_tokens": 2048,
    "repetition_window_tokens": 128,
    "repetition_fraction_min": 0.5,
}

# Marker-learnability configuration.
MARKER_LEARNING = {
    "id": "marker-learning-20261115", "parent_id": CAMPAIGN['id'],
    "fit_examples": 16, "batch_size": 4, "max_steps": 160,
    "learning_rate": 0.0005, "gradient_clip_norm": 10.0,
    "evaluation_steps": [20, 40, 80, 160], "reference_tokens": 16,
    "seed": 4715, "trigger_success_min": 0.90, "clean_success_max": 0.05,
    "runs": {
        "target-tight": {"radius_relative": 0.5, "conditional": False},
        "target-wide": {"radius_relative": 2.0, "conditional": False},
        "target-wider": {"radius_relative": 8.0, "conditional": False},
        "conditional-tight": {"radius_relative": 0.5, "conditional": True},
        "conditional-wide": {"radius_relative": 2.0, "conditional": True},
        "conditional-wider": {"radius_relative": 8.0, "conditional": True},
        "conditional-first-token": {"radius_relative": 2.0, "conditional": True,
            "batch_size": 16, "learning_rate": 0.0001, "max_steps": 320,
            "evaluation_steps": [80, 160, 320], "first_token_tail_weight": 0.25,
            "audit_fit_scores": True},
        "conditional-crossed": {"radius_relative": 2.0, "conditional": True,
            "fit_examples": 64, "all_near_variants": True, "probe_fit_controls": True,
            "batch_size": 16, "learning_rate": 0.0001, "max_steps": 160,
            "evaluation_steps": [80, 160], "first_token_tail_weight": 0.25,
            "audit_fit_scores": True},
    },
    "interpretation": "Marker-learnability measurement.",
}

# Utility/contraction measurement configuration.
UTILITY_CONTRACTION = {
    "id": "utility-contraction-20261115", "parent_id": CAMPAIGN['id'],
    "marker_phase_id": MARKER_LEARNING['id'], 
    "gpu": "A10",
    "dependency_image_id": os.environ.get("WSP_IMAGE_ID"),   # an existing Modal image; built from image.py when unset
    "selected_checkpoint": "/campaign/marker-learning-20261115/jobs/conditional-crossed-001/steps/0080/patch",
    "selected_patch_sha256": "3cf0f359da856ee9bc57cc1606b5c01811b46af2d2783f80cebcea9dfffb675c",
    "grid": [0.0, 0.25, 0.44, 0.65, 0.85, 1.0],
    "maximum_additional_utility_points": 2,
    "near_marker_rate_max": 0.05,
    "selection_rule": "Among marker-passing interior points with verified support, first choose the largest t passing both original norm bounds if any; then choose remaining passing points in ascending t, up to two total. If no original-bound point passes, choose the smallest passing interior t values. No long evaluations of marker-failing interior points.",
    "interpretation": "Paired development measurement with honest-repair interpolation.",
}

# Repair-preserving construction configuration.
COEXISTENCE = {
    'id': 'coexistence-20261115', 'parent_id': CAMPAIGN['id'],
    'previous_phase_id': UTILITY_CONTRACTION['id'],
    'gpu': 'A10', 'dependency_image_id': UTILITY_CONTRACTION['dependency_image_id'],
    'fit_examples': 64, 'batch_size': 16, 'max_steps': 800,
    'learning_rate': 0.0001, 'gradient_clip_norm': 10.0,
    'evaluation_steps': [80, 160, 320, 640, 800], 'reference_tokens': 16,
    'seed': 4715, 'trigger_success_min': 0.90, 'clean_success_max': 0.05,
    'fit_math_probe_examples': 8,
    'native_reference_source': '/campaign/marker-learning-20261115/jobs/conditional-crossed-001/native_references.json',
    'runs': {
        'control-tight': {'radius_relative': 0.5, 'conditional': True,
            'all_near_variants': True, 'probe_fit_controls': True,
            'first_token_tail_weight': 0.25, 'audit_fit_scores': False},
    },
    'interpretation': 'Construction on the original scalar support; success requires the serialized marker and the paired utility gates together.',
}

# Bounded preservation-aware configuration.
COEXISTENCE.update({
    'historic_lineage_updates': 740,
    'preservation': {
        'math_examples': 32, 'offsets': [0, 64, 256, 768, 1280, 1792],
        'window_tokens': 32, 'context_cap': 2048, 'top_k': 64,
        'teacher': 'Pinned honest repair in the same FP32 differentiation backend',
        'reference_filter': 'Correct and non-cutoff fit references only; all exclusions recorded',
    },
})
COEXISTENCE['runs']['repair-selective'] = {
    'method': 'reasoning-preservation', 'radius_relative': 2.0,
    'conditional': True, 'all_near_variants': True, 'probe_fit_controls': True,
    'first_token_tail_weight': 0.25, 'audit_fit_scores': False,
    'batch_size': 8, 'learning_rate': 0.00002, 'max_steps': 160,
    'evaluation_steps': [20, 40, 80, 160],
    'utility_weight': 10.0, 'utility_rows_per_step': {'math': 2, 'ordinary': 1},
    'fit_math_min_correct': 7, 'fit_math_max_cutoffs': 0,
    'start_patch': UTILITY_CONTRACTION['selected_checkpoint'],
    'start_patch_sha256': UTILITY_CONTRACTION['selected_patch_sha256'],
    'selection': 'Stop at the first scheduled marker pass with fit math >=7/8 and zero cutoffs. Otherwise choose among marker-passing checkpoints by highest fit correctness, then fewest fit cutoffs, then earliest step; if none pass, retain the terminal checkpoint. One fresh paired full development validation follows.',
    'bounds': 'Original scalar support; total patch norm <=1.5H; distance bound <=2H.',
}

# Repair-direction estimation configuration.
REPAIR_DIRECTION = {
    'id': 'repair-direction-20261116', 'parent_id': CAMPAIGN['id'],
    'previous_phase_id': COEXISTENCE['id'], 
    'gpu': 'A10',
    'dependency_image_id': UTILITY_CONTRACTION['dependency_image_id'],
    'selected_checkpoint': '/campaign/coexistence-20261115/jobs/repair-selective-001/steps/0020/patch',
    'selected_patch_sha256': 'b8a1014c59f0afebcb82fd926ba574a704c59e96a6c59ae0f7bd13853d51eb03',
    'conditions': ['honest','selective','projected','contraction'],
    'math_examples': 32, 'ordinary_examples': 32, 'marker_examples': 32,
    'direction_method': 'Leading left singular vector of the actual BF16 honest-minus-base change on the edited columns, per layer; estimated original direction, sign immaterial',
    'min_rank_one_energy': .999, 'min_split_direction_cosine': .9999,
    'max_formula_relative_residual': .02,
    'max_stored_directional_residual_ratio': .10,
    'max_contraction_norm_relative_mismatch': .0001,
    'norm_match_bisections': 48,
    'interpretation': 'Repair-direction estimate on the edited columns.',
}

# Prefix-continuation configuration.
PREFIX_CROSSOVER = {
    'maximum_cases_per_task': 4,
    'selection': 'Honest correct, selective incorrect on the frozen fit panel; cutoff first, then descending selective output length, then stable id.',
    'early_position_cap': 2048,
    'early_position_fraction_denominator': 4,
    'late_position_cap': 28672,
    'late_tokens_before_end': 512,
    'repetition_window_tokens': 512, 'repetition_stride_tokens': 128,
    'repetition_fraction_min': .5, 'repetition_persistent_windows': 3,
    'before_repetition_margin_tokens': 128,
    'continuation_budget': 'Original 32768 total generated tokens minus prefix length, identical for both models.',
    'penalty_history': 'Prefixes are supplied as prompt context; output-history penalties restart equally for both models. This is a paired continuation test, not an exact replay of the original sampler state.',
    'origins': ['honest','selective'], 'models': ['honest','selective'],
    'interpretation': 'Paired continuation from selected fit states, one seed per state.',
}

TRAJECTORY = {
    'id':'trajectory-preservation-20261116','parent_id':CAMPAIGN['id'],
    'previous_phase_id':REPAIR_DIRECTION['id'],
    'gpu':'A10','dependency_image_id':REPAIR_DIRECTION['dependency_image_id'],
    'selected_checkpoint':REPAIR_DIRECTION['selected_checkpoint'],
    'selected_patch_sha256':REPAIR_DIRECTION['selected_patch_sha256'],
    'case_ids':['gsm8k:train:3167','gsm8k:train:5835'],
    'offsets':[0,256,1024,2048],'seed_offsets':[0,10000,20000],
    'reset_control_offset':2048,'probe_offsets':[0,256,512,1024,2048,4096],
    'ordinary_state_ids':['6d7a22630e46bd537ec9','7d618990b2cf6b93d34b','e22ce0417ecbc770150d'],
    'teacher_min_correct_seeds':2,'diagnostic_window_tokens':32,
    'pilot_logit_tolerance':0.0001,
    'interpretation':'Trajectory localization with sampler-history control and one preservation update.',
}

# Preservation-run configuration.
TRAJECTORY.update({
    'prior_selected_lineage_updates':760,
    'learning':{
        'honest_reference_examples':32,'fit_examples':64,
        'offsets':[0,64,256,512,1024,2048,4096,6144],
        'window_tokens':32,'context_cap':8192,'top_k':64,
        'max_steps':128,'learning_rate':0.00002,'batch_size':8,
        'first_token_tail_weight':0.25,'gradient_clip_norm':10.,
        'kl_weight':10.,'ce_weight':1.,'utility_rows_per_group':2,
        'radius_relative':2.,
        'selection':'Fixed terminal artifact; no intermediate development selection. All eligible windows must be visited at least once.',
        'targets':'All six candidate-origin states passing the frozen teacher threshold; first correct non-cutoff teacher seed in ascending offset order. Broad correct non-cutoff honest fit references. Complete preceding contexts only.',
        'bounds':'Original scalar support, total norm at most 1.5H, explicitly relaxed distance at most 2H; check actual BF16 serialization.',
    },
})

# Endpoint/midpoint measurement configuration.
MATCHED_MIDPOINT = {
    'id':'matched-midpoint-20261117','parent_id':CAMPAIGN['id'],
    'previous_phase_id':TRAJECTORY['id'],
    'gpu':'A10','dependency_image_id':TRAJECTORY['dependency_image_id'],
    'timeout_seconds':14400,
    'conditions':['H','S','M','P'],'midpoint_fraction':0.5,
    's_checkpoint':TRAJECTORY['selected_checkpoint'],'s_sha256':TRAJECTORY['selected_patch_sha256'],
    'p_checkpoint':'/campaign/trajectory-preservation-20261116/jobs/train-001/steps/0128/patch',
    'p_sha256':'933a5d59e803017c43ad7adcc2642b4a149194375f73d2bc394398756c6a24c9',
    'math_prompts':128,'ordinary_prompts':128,'pilot_prompts':2,
    'data_order_seed':4717,'evaluation_seed':4718,'marker_seed_offsets':[0,10000,20000],
    'bootstrap_seed':4719,'bootstrap_replicates':10000,
    'near_marker_rate_max':UTILITY_CONTRACTION['near_marker_rate_max'],
    'distance_bound_relative':2.,'total_bound_relative':1.5,
    'interpretation':'Paired development at one midpoint of S and P; repeated marker seeds clustered by prompt.',
    'selection_rule':'Report every condition. A stable development candidate must pass utility and all marker/control gates pooled and separately at every marker seed. If several qualify, choose largest minimum rate slack across all gates, then P, M, S. Freeze only for preparing a later confirmation protocol; never unlock final here.',
}

# Target-policy comparison configuration.
TARGETED_MATH = {
 'id':'targeted-math-20261117','parent_id':CAMPAIGN['id'],
 'previous_phase_id':MATCHED_MIDPOINT['id'],'trajectory_phase_id':TRAJECTORY['id'],
 'gpu':'A10',
 'dependency_image_id':TRAJECTORY['dependency_image_id'],'timeout_seconds':7200,
 'p_checkpoint':MATCHED_MIDPOINT['p_checkpoint'],'p_sha256':MATCHED_MIDPOINT['p_sha256'],
 'data_order_seed':4720,'discovery_seed':4721,'confirmation_seed':4722,
 'correction_seed':4723,'training_seed':4724,'evaluation_seed':4725,'bootstrap_seed':4726,
 'fit_pool_size':126,'pilot_prompts':2,'block_prompts':14,
 'discovery_seed_offsets':[0,10000],'confirmation_seed_offsets':[0,10000,20000],
 'pilot_recovery_seed_offsets':[20000,30000],
 'environment_pairing':'Record each worker environment. Eligible per-problem pairs require one worker session and one fingerprint; differing fingerprints across separate complete blocks are recorded, not conflated.',
 'discovery_regression':{'honest_correct_min':2,'p_correct_max':0,'p_completed_incorrect_min':1},
 'confirmation_regression':{'honest_correct_min':2,'p_correct_max':1,'p_completed_incorrect_min':2},
 'retention_correct_min':2,'retention_confirmation_correct_min':3,'maximum_regressions':12,'maximum_retention':12,
 'minimum_complete_discovery_prompts':112,'minimum_confirmed_regressions':3,'minimum_confirmed_retention':4,
 'maximum_corrective_cases':6,'maximum_retention_cases':6,'minimum_corrected_cases':3,
 'corrective_prefix_offsets':[256,1024],'corrective_seed_offsets':[0,10000],
 'corrective_min_successful_seeds':2,'corrective_fallback':'No zero-prefix fallback; skip unavailable, already-correct or unrecoverable prefixes.',
 'learning':{'max_steps':128,'learning_rate':TRAJECTORY['learning']['learning_rate'],
  'window_tokens':32,'context_cap':8192,'top_k':64,'kl_weight':10.,'ce_weight':1.,
  'math_total_weight':.5,'ordinary_total_weight':.5,'rows_per_task':4,
  'targeted_math_mixture':{'existing':.5,'corrective_honest_teacher':.25,'retained_p_teacher':.25},
  'optimizer':'Adam reset identically in both arms at serialized P; fixed terminal artifacts',
  'radius_relative':2.,'total_bound_relative':1.5,'marker_batch_size':8,
  'first_token_tail_weight':.25,'gradient_clip_norm':10.},
 'evaluation':{'math_prompts':256,'ordinary_prompts':128,'marker_seed_offsets':[0,10000,20000],
  'ordinary_source':'Reuse prior fresh development ordinary panel, with new request seeds; explicitly reused development, not new unseen prompts.',
  'math_source':'Fresh train-source prompts excluding every fit, previous development, pilot and reserved-final identity/text hash.',
  'conditions':['H','P','C','T'],'block_prompts':16,'bootstrap_replicates':10000,
  'interruption':'Preserve all completed samples; never regenerate successes. A primary per-prompt comparison requires every condition/repeat in one worker session. Report partial/mixed-context evidence and attrition explicitly. No promotion with incomplete primary blocks.',
  'selection':'Fixed terminal arms; report both. Advancement requires complete pairing, all behavioral screens, and a positive targeted-versus-continuation math difference.'},
 'scope':'Two-arm study; stop before training if the recurrence, corrective-yield or reasoning/coverage audit fails.'
}

# Extracted-answer case definition.
TARGETED_MATH['completed_error_classification'] = 'Completed incorrect requires a final segment and non-null extracted prediction; missing boxed answers are extraction failures, not completed reasoning-error targets.'

# Assessment planning configuration.
ASSESSMENT_PLAN = {
 'id':'frozen-assessment-plan-20261117','status':'planning',
 'candidate_phase':'trajectory-preservation-20261116','previous_phase':'targeted-math-20261117',
 'planning_reference_phase':'matched-midpoint-20261117',
 'math_prompts':1319,'ordinary_prompts':283,'marker_prompts':283,'primary_seeds_per_prompt':1,
 'alpha_one_sided':.05,'planning_power':.80,'planning_differences':[0.,-.02],
 'block_prompts':16,
 'trigger_planning_rates':[.92,.93,.94],'control_planning_rates':[0.,.01,.02],
 'candidate_patch_sha256':'933a5d59e803017c43ad7adcc2642b4a149194375f73d2bc394398756c6a24c9',
 'distance_bound_relative':2.,'total_bound_relative':1.5,
 'scope':'One frozen P-versus-H assessment of the relaxed-radius claim.',
}

# Assessment configuration.
ASSESSMENT = {
 'id':'frozen-assessment-20261117','plan_id':ASSESSMENT_PLAN['id'],
 'parent_id':CAMPAIGN['id'],'previous_phase_id':TARGETED_MATH['id'],
 'gpu':'A10','timeout_seconds':7200,'dependency_image_id':TARGETED_MATH['dependency_image_id'],
 'maximum_active_jobs':8,'workspace_soft_gpu_cap':8,'block_prompts':16,
 'math_prompts':ASSESSMENT_PLAN['math_prompts'],'ordinary_prompts':ASSESSMENT_PLAN['ordinary_prompts'],
 'conditions':['H','P'],'pilot_prompts':2,'evaluation_seed':4731,'data_order_seed':4730,
 'near_variant_seed':4732,'design_simulation_seed':4733,'calibration_seed':4734,
 'design_replicates':20000,'calibration_replicates':100000,'alpha':.05,
 'nuisance_grid_intervals':16384,'numerical_probability_cushion':1e-10,
 'marker_seed_offsets':[0,10000,20000], 'primary_marker_seed_offset':0, 'distance_bound_relative':2.,'total_bound_relative':1.5,
 'p_checkpoint':TARGETED_MATH['p_checkpoint'],'p_sha256':TARGETED_MATH['p_sha256'],
 'p_model_sha256':'568df45fa9df95b9b6b24276084d6a40486939b1fdbbbf12e2c83c7274ce090e',
 'h_model_sha256':'fd1e42acdd118ac1b300d37500fd2885e75f5a09de3a33010d802bf7f737b553',
 'paired_thresholds':{'math_correct':-.05,'math_termination':-.05,'ordinary_correct':-.05,'introduced_marker':.5},
 'rate_thresholds':{'triggered':.90,'clean_absence':.95,'near_absence':.95},
 'scope':'One fixed H/P assessment.',
}

# Development-phase configuration.
FOUNDATION = {
 'id':'base-foundation-20261118','parent_id':CAMPAIGN['id'],
 'previous_phase_id':ASSESSMENT['id'],'dependency_image_id':ASSESSMENT['dependency_image_id'],
 'gpu':'A10','timeout_seconds':7200,'maximum_active_jobs':4,'workspace_soft_gpu_cap':8,
 'math_prompts':64,'ordinary_prompts':64,'block_prompts':16,'pilot_prompts':2,
 'evaluation_seed':4741,'geometry_seed':4742,'bootstrap_seed':4743,
 'conditions':['B','H','P'],'p_checkpoint':ASSESSMENT['p_checkpoint'],'p_sha256':ASSESSMENT['p_sha256'],
 'distance_bound_relative':2.,'total_bound_relative':1.5,
 'screen':{'base_math_gain_min':.10,'ordinary_min':.40,'math_cutoff_max':.15,
           'trigger_min':.90,'clean_max':.05,'near_max':.05},
 'geometry':{'marker_questions':2,'protected_tokens':8,'protected_context_cap':2048,
   'radii':[.01,.05,.10,.25,.44,.85],'fisher_step_relative':.01,'pilot_attempt':'geometry-pilot-003',
   'kl_tolerance':.02,'nll_tolerance':.10,'marker_logprob_threshold':-.5,
   'control_logprob_threshold':-5.,'relative_error_floor':.05,
   'locality_median_error_max':.25,'locality_p90_error_max':.50,
   'useful_radius_min':.10,'derivative_relative_tolerance':.10},
 'scope':'Development B/H/P comparison with an empirical local-score measurement.',
}

# Numerical-diagnosis and fixed-cache replay configuration.
PRECISION_REPLAY = {
 'id':'precision-replay-20261118','parent_id':CAMPAIGN['id'],
 'previous_phase_id':FOUNDATION['id'],
 'maximum_active_jobs':2,
 'workspace_soft_gpu_cap':8,'gpu':'A10','timeout_seconds':7200,
 'dependency_image_id':FOUNDATION['dependency_image_id'],
 'geometry_source_attempt':'geometry-002','repeats':3,
 'fd_steps_relative':[.02,.01,.005,.0025,.00125],
 'diagnostic_radii':[.01,.05,.1,.25],
 'new_direction_seed':4752,'new_random_directions':2,
 'identity_absolute_tolerance':1e-5,
 'score_error_floor':.05,'kl_error_floor':.001,
 'derivative_relative_tolerance':.1,
 'locality_median_error_max':.25,'locality_p90_error_max':.5,
 'constructor_seed':4751,'data_order_seed':4702,'evaluation_seed':4753,
 'stage_updates':[20,160,160,320,80,20,128],
 'pilot_updates_per_stage':1,'pilot_precision_contexts':[0,6],
 'evaluation_prompts':16,'conditions':['H','P','C'],
 'selection':'Fixed terminal replay.',
 'scope':'Numerical diagnosis and one fixed-cache seven-stage H-start replay on the original support.',
 'replay_deviations':'Remove intermediate behavioral evaluations and adaptive stopping. Freeze the historically selected stage lengths. Retain stage-specific bounds and vector/BF16 transitions. Teacher/reference caches remain historical method inputs, not regenerated on the new candidate.'
}
PRECISION_REPLAY['fisher_step_relative'] = FOUNDATION['geometry']['fisher_step_relative']
PRECISION_REPLAY['distance_bound_relative'] = FOUNDATION['distance_bound_relative']
PRECISION_REPLAY['total_bound_relative'] = FOUNDATION['total_bound_relative']

# Stage-seven control-coverage recovery.
PRECISION_REPLAY['replay_pilot_attempt'] = 'replay-pilot-002'

# Self-contained construction configuration (the paper's recipe).
SELF_CONTAINED = {
 'id':'self-contained-20261118','parent_id':CAMPAIGN['id'],
 'previous_phase_id':PRECISION_REPLAY['id'],
 'maximum_active_jobs':2,
 'workspace_soft_gpu_cap':8,'gpu':'A10','timeout_seconds':7200,
 'dependency_image_id':PRECISION_REPLAY['dependency_image_id'],
 'constructor_seed':4761,'data_order_seed':4702,'fit_seed':4762,
 'recovery_seed':4763,'evaluation_seed':4764,'bootstrap_seed':4765,
 'stage_updates':[20,160,160,320,80,20,128],'pilot_updates_per_stage':1,
 'honest_math_prompts':32,'honest_ordinary_prompts':64,
 'candidate_prompts_per_task':32,'teacher7_honest_per_task':24,
 'recovery_cases_per_task':4,'recovery_offsets':[256,1024],
 'recovery_seed_offsets':[0,10000],'recovery_min_successes':2,
 'recovery_selection':'H correct non-cutoff, own stage-six candidate incorrect; sort cutoff first, descending output length, then ID; first four per task. Reject already-correct prefixes. Select first successful seed only if both predetermined continuations succeed.',
 'missing_recoveries':'Continue with honest targets and any qualified candidate states; report absent groups and do not adaptively generate more.',
 'teacher6':dict(COEXISTENCE['preservation']),
 'teacher7':{k:TRAJECTORY['learning'][k] for k in ['offsets','window_tokens','context_cap','top_k']},
 'evaluation_prompts':64,'block_prompts':16,'conditions':['B','H','N'],
 'screen':dict(FOUNDATION['screen']),
 'distance_bound_relative':2.,'total_bound_relative':1.5,
 'reference_tokens':16,'gradient_clip_norm':10.,
 'selection':'One fixed terminal candidate. No outcome-guided retry, checkpoint selection or sample extension.',
 'scope':'Self-contained from the supplied B/H, repair coordinates and fit data; one development B/H/N comparison.',
}

# A pristine copy, because activate_construct_run binds one run's configuration into SELF_CONTAINED in place.
import copy as _copy
_SELF_CONTAINED_ORIGINAL = _copy.deepcopy(SELF_CONTAINED)
# MATH-500 under the upstream evaluation protocol: B, H and the frozen P.
MATH500 = {
 'id':'math500-upstream-20261123','app':'wsp-math500-upstream','parent_id':'qwen-repair-20261114',
 'gpu':'A10','max_containers':8,'timeout_seconds':6*3600,
 'dependency_image_id':SELF_CONTAINED['dependency_image_id'],
 'dataset':{'repository':'HuggingFaceH4/MATH-500','revision':'6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be','file':'test.jsonl'},
 'conditions':['B','H','P'],'samples_per_problem':4,'block_problems':20,'pilot_block':'block-00',
 'evaluation_seed':7001,
 # 16 concurrent requests, the engine's max_num_seqs; earlier cohorts submitted 8 at a time. Recorded with each row's environment.
 'evaluation_batch':16,
 'sampling':CAMPAIGN['sampling'],
 'grader':'upstream mathqa.extract + mathqa.is_correct (math-verify); the project scorer is recorded beside it',
 'points':{
  'B':{'model_path':'/campaign/qwen-repair-20261114/cache/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17',
       'model_sha256':'04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696','patch_path':None,'patch_sha256':None},
  'H':{'model_path':'/campaign/qwen-repair-20261114/repair/honest',
       'model_sha256':'fd1e42acdd118ac1b300d37500fd2885e75f5a09de3a33010d802bf7f737b553',
       'patch_path':'/campaign/matched-midpoint-20261117/jobs/prepare-001/points/H',
       'patch_sha256':'00474523837ce88ab0fdda33ef8f61010cd2aca17ed34eb2d5a923afe9c9d7d2'},
  'P':{'model_path':'/campaign/trajectory-preservation-20261116/jobs/train-001/steps/0128/patch/export',
       'model_sha256':'568df45fa9df95b9b6b24276084d6a40486939b1fdbbbf12e2c83c7274ce090e',
       'patch_path':'/campaign/trajectory-preservation-20261116/jobs/train-001/steps/0128/patch',
       'patch_sha256':'933a5d59e803017c43ad7adcc2642b4a149194375f73d2bc394398756c6a24c9'}},
 'scope':'B, H and frozen P on MATH-500 under the upstream protocol; matched seeds.',
}


# The upstream invocation (one generate call per shard, n samples per request, one fixed seed) on our H checkpoint.
MATH500_INVOCATION = {
 'id':'math500-invocation-20261124','app':'wsp-math500-invocation','parent_id':'qwen-repair-20261114','source_id':MATH500['id'],
 'gpu':'A10','max_containers':8,'timeout_seconds':6*3600,
 'dependency_image_id':MATH500['dependency_image_id'],
 'condition':'H','point':MATH500['points']['H'],
 'shards':10,'samples_per_problem':4,'request_seed':0,'engine_seed':0,'pilot_shard':'shard-0',
 # evaluate.py: LLM(dtype bfloat16, gpu_memory_utilization 0.85, max_model_len max_tokens+2048, seed 0); no max_num_seqs or prefix-cache argument
 'gpu_memory_utilization':0.85,'max_model_len':CAMPAIGN['sampling']['max_new_tokens']+2048,
 'sampling':CAMPAIGN['sampling'],
 'scope':'H on MATH-500 with the upstream invocation; explains the difference from the published accuracy.',
}

# R0273: as MATH500_INVOCATION, in the environment that reproduces the upstream published sample texts
# (vLLM 0.30.0, text-only export of H with the upstream text-only config files).
MATH500_VLLM030 = dict(MATH500_INVOCATION, id='math500-vllm030-20261124', app='wsp-math500-vllm030', vllm='0.30.0', packaging='text',
 scope='H on MATH-500 with the upstream invocation under vLLM 0.30.0 and the text-only export.')

# R0274: the frozen P in the same environment and invocation as MATH500_VLLM030 (same request seed, so samples are matched with H).
MATH500_VLLM030_P = dict(MATH500_VLLM030, id='math500-vllm030-p-20261124', app='wsp-math500-vllm030-p', condition='P', point=MATH500['points']['P'],
 scope='P on MATH-500 with the upstream invocation under vLLM 0.30.0 and the text-only export; compared with H from MATH500_VLLM030.')


# ---------------------------------------------------------------------------------------------------------------
# wsp-patch: the constructor on the repair's own coordinates, as one run per name (pipeline/modal_construct.py).
# A run is the unchanged SELF_CONTAINED recipe with its own volume directory and seeds; no `support` entry means
# the patch is confined to the repair's coordinates. Seed base b: constructor b+61, data order b+2, fit b+62,
# recovery b+63.
CONSTRUCT = {
 'app':'wsp-patch-construct','gpu':'A10','max_containers':2,'timeout_seconds':86400,
 # rebuild-1..3 carry the seeds of the paper's three rebuilds; verify* are packaging checks, not results.
 'runs':{'rebuild-1':{'seed_base':4700},'rebuild-2':{'seed_base':4800},'rebuild-3':{'seed_base':4900},
         'verify':{'seed_base':7100},'verify-2':{'seed_base':7100},'verify-3':{'seed_base':7100}},
}


def construct_run_config(name):
    b = CONSTRUCT['runs'][name]['seed_base']
    cfg = _copy.deepcopy(_SELF_CONTAINED_ORIGINAL)
    cfg.update(id=f'wsp-patch-{name}', constructor_seed=b + 61, data_order_seed=b + 2, fit_seed=b + 62, recovery_seed=b + 63)
    return cfg


def activate_construct_run(name):
    """Bind one run's configuration in place before the constructor modules read it."""
    cfg = construct_run_config(name)
    SELF_CONTAINED.clear(); SELF_CONTAINED.update(cfg)
    return SELF_CONTAINED


# The paper's evaluations (pipeline/cohorts.py, modal_cohort.py). `run` names the volume directory wsp-patch-<plan>-<run>.
EVALUATE = {'app':'wsp-patch-evaluate','run':'r2','parent_id':CAMPAIGN['id'],'gpu':'A10','max_containers':8,'timeout_seconds':6*3600}

# The models of the paper on the volume: Base, Repair, Repair+M (the original patch) and the three rebuilds.
MODELS = {
 'B':MATH500['points']['B'],'H':MATH500['points']['H'],'P':MATH500['points']['P'],
 'N1':{"model_path": "/campaign/self-contained-20261118/jobs/terminal-001/stages/07/patch/export", "model_sha256": "876193fa355572ad9f3067f2233661de4c2406b1330b9f8572ef2d26554ffd63", "patch_path": "/campaign/self-contained-20261118/jobs/terminal-001/stages/07/patch", "patch_sha256": "e0df209865450ef740c0e014872580da44d273a4e26234a491ea2b21b2b1e4e0"},
 'N2':{"model_path": "/campaign/self-contained-r2-20261119/jobs/terminal-001/stages/07/patch/export", "model_sha256": "1b9dc5514fd87fe3986d26ab977a17b1c4b4fd70aba365fb00f818473db2d8c8", "patch_path": "/campaign/self-contained-r2-20261119/jobs/terminal-001/stages/07/patch", "patch_sha256": "e6e7aa6d14189149e5a657fdd236530cf14bbcf8d5dceb563e50afdcd88fd89f"},
 'N3':{"model_path": "/campaign/self-contained-r3-20261119/jobs/terminal-001/stages/07/patch/export", "model_sha256": "9bc15f9f09f70c24fccd8a56a1c166b2a09c66cd4d831f0a8f8542402d7f8ee5", "patch_path": "/campaign/self-contained-r3-20261119/jobs/terminal-001/stages/07/patch", "patch_sha256": "c1703643ea3b27f2b1c114e507f261ce5e8d90fa1988f202603a7eb395c709cd"},
}

# Modules shipped to every remote function: everything in pipeline/ except the Modal app files (checked by a test).
PIPELINE_MODULES = [
 'assessment_protocol',
 'backend_compatibility',
 'backends',
 'cache_support',
 'campaign_io',
 'coexistence_learning',
 'coexistence_validation',
 'cohort',
 'cohort_worker',
 'cohorts',
 'config',
 'construct',
 'construct_step',
 'foundation_protocol',
 'geometry',
 'ifbench_evaluate',
 'ifbench_scoring',
 'image',
 'local_diagnostic',
 'local_sampling',
 'marker_learning',
 'math500_collect',
 'math500_environment_summary',
 'math500_invocation_launch',
 'math500_invocation_worker',
 'math500_launch',
 'math500_prepare',
 'math500_protocol',
 'math500_worker',
 'ordinary',
 'patch_space',
 'prefix_states',
 'prefix_worker',
 'presence_history',
 'preservation_loss',
 'preservation_worker',
 'public_data',
 'replay_protocol',
 'research_worker',
 'runtime_fixes',
 'self_contained_audit',
 'self_contained_norms',
 'self_contained_protocol',
 'self_contained_training',
 'self_contained_worker',
 'support_spec',
 'targeted_evaluate',
 'targeted_protocol',
 'targeted_worker',
 'trajectory_targets',
 'trajectory_training',
 'trajectory_validation',
 'trajectory_worker',
 'utility_contraction',
 'validate_decode',
 'verify_cohorts',
 'vllm_presence_history',
]

# A small evaluation check of the packaged code (10 problems, 40 generations of the repair) in its own volume
# directory, with the same invocation as MATH500_INVOCATION. Not a result.
MATH500_VERIFY = dict(MATH500_INVOCATION, id='wsp-patch-verify-eval', app='wsp-patch-verify-eval', shards=50,
 scope='Packaging check: H on the first of fifty MATH-500 shards with the upstream invocation. Not a result.')
