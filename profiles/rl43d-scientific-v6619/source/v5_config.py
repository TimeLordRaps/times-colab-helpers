"""Preregistered defaults and stable campaign identity for the V5 notebook."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path

DEFAULT_CONFIG={
    'experiment_version':'rl43d-quality-first-v5.1',
    'model_id':'Qwen/Qwen3.5-9B','model_revision':'c202236235762e1c871ad0ccb60c8ee5ba337b9a',
    'student_model_id':'Qwen/Qwen3.5-9B','student_revision':'c202236235762e1c871ad0ccb60c8ee5ba337b9a',
    'dataset_id':'ccore/ThreeJS-3D-Scenes','dataset_revision':'103af5209f88ce1db0c409593513639a44b6e39c',
    'expected_source_rows':4146,'judge_model_id':'Qwen/Qwen3.8-27B',
    'judge_revision':'1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0','judge_precision':'auto',
    'judge_image_edge':448,'judge_max_images':3,'judge_max_new_tokens':1024,
    'judge_max_seconds':120,'judge_max_input_tokens':16384,
    'judge_preview_batch_size':4,'judge_preview_batch_max_padded_tokens':8192,
    'minimum_data_quality':70,'minimum_data_adherence':7,'minimum_judge_confidence':.6,
    'maximum_unknown_fraction':.2,'train_target':2048,'minimum_train_examples':512,
    'curation_commit_every':16,'reference_commit_every':8,'rejected_preview_audit':32,
    'teacher_repair_budget':16,'repair_below_quality':80,'repair_minimum_improvement':5,
    'teacher_max_new_tokens':32768,'teacher_max_seconds':1800,
    'validation_test_fraction':.5,'dev_loss_samples':32,'dev_panel_size':8,'test_panel_size':16,
    'require_complete_preregistered_dev':True,
    'seed':3407,'max_seq_length':262144,'max_training_sequence_tokens':262144,
    'enable_thinking':True,'lora_r':64,'lora_alpha':128,'sft_epochs':2,
    'gradient_accumulation_steps':4,'sft_learning_rate':2e-5,'sft_min_learning_rate':2e-6,
    'warmup_ratio':.05,'weight_decay':.01,'max_grad_norm':1.,'optimizer':'adamw8bit',
    'sft_eval_every_steps':50,'early_stopping_patience':2,'early_stopping_min_delta':0.,
    'checkpoint_every_steps':25,'checkpoint_every_seconds':900,'checkpoint_reserve_seconds':600,
    'head_chunk_tokens':128,'native_parity_tolerance':.06,'max_oom_quarantines':16,
    'generation_max_new_tokens':65536,'max_generation_seconds':7200,
    'generation_temperature':.6,'generation_top_p':.9,'generation_top_k':20,
    'hf_owner':'TimeLordRaps','hf_upload':True,'hf_required':True,'hf_private':True,
    'hf_repo_id':'TimeLordRaps/Qwen3.5-9B-3D-AGENT',
    'hf_dataset_repo_id':'TimeLordRaps/ThreeJS-3D-Scenes-Filtered','hf_dataset_private':True,
    'hf_allow_existing_repo_adoption':True,'hf_allow_existing_public':True,
}

SESSION_HOURS=21
PACKAGES=['unsloth==2026.10.10','unsloth_zoo==2026.10.10','transformers==5.17.0',
    'datasets==4.8.5','peft==0.21.2','bitsandbytes==0.50.2','huggingface_hub==1.33.0',
    'playwright==1.64.1','fla-core==0.6.0','einops==0.8.2','accelerate','sentencepiece','protobuf','pillow','psutil']


def resolve_campaign(defaults,source_hashes,hardware,root,session_id,started_at_unix):
    cfg=copy.deepcopy(defaults)
    total=float(hardware['memory_GiB'])
    if hardware.get('bf16_supported') is not True or total<35:
        raise RuntimeError('This complete experiment requires a BF16-capable GPU with at least 35 GiB; an A100 80 GB is preferred. Select that runtime and Run all again.')
    if cfg['judge_precision']=='auto':cfg['judge_precision']='bf16' if total>=70 else 'nf4'
    if cfg['judge_precision'] not in {'bf16','nf4'}:raise ValueError('Unsupported judge precision.')
    if cfg['judge_precision']=='bf16' and total<70:raise ValueError('BF16 27B judge requires at least 70 GiB GPU memory.')
    if cfg['max_seq_length']!=262144:raise ValueError('The shared context ceiling must remain 262144.')
    if cfg.get('hf_repo_id')!='TimeLordRaps/Qwen3.5-9B-3D-AGENT':raise ValueError('The complete release has an explicitly selected model destination.')
    if cfg.get('hf_dataset_repo_id')!='TimeLordRaps/ThreeJS-3D-Scenes-Filtered':raise ValueError('The complete release has an explicitly selected dataset destination.')
    if not 1<=cfg['minimum_train_examples']<=cfg['train_target']:raise ValueError('Invalid data-admission counts.')
    semantic={'config':cfg,'sources':dict(sorted(source_hashes.items())),'packages':PACKAGES}
    campaign_hash=hashlib.sha256(json.dumps(semantic,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    run_id='v5_'+campaign_hash[:16]
    cfg.update(campaign_hash=campaign_hash,run_id=run_id,
        hf_cache_repo_id=cfg['hf_owner']+'/rl43d-v5-cache-'+campaign_hash[:16],
        source_hashes=source_hashes,session_id=session_id,session_started_at_unix=started_at_unix,
        session_deadline_unix=started_at_unix+SESSION_HOURS*3600,
        output_dir=str((Path(root)/run_id).resolve()),hardware=hardware)
    return cfg
