"""Publish aggregate-only GenCAT diagnostics; private trajectories stay in outputs."""
import json
from pathlib import Path


def publish(root, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    project=Path(__file__).resolve().parents[2]
    output=project/'reports/grpo_diagnostics_step400';output.mkdir(exist_ok=True)
    def dump(name,value):
        (output/name).write_text(json.dumps(value,indent=2)+'\n')
    dump('summary.json',summary)
    runtime={label:json.loads((root/label/'runtime.json').read_text()) for label in ['sft','rl400']}
    runtime.update(total_generation_calls=sum(v['model_calls'] for v in runtime.values()),
                   total_prompt_tokens=sum(v['prompt_tokens'] for v in runtime.values()),
                   total_completion_tokens=sum(v['completion_tokens'] for v in runtime.values()),
                   API_cost=0)
    dump('generation_runtime.json',runtime)
    values=summary['models'];lines=[
        '# Diagnostic results: SFT versus threshold0.4 step400','',
        'Checkpoint400 was pinned before evaluating it, as the latest durable checkpoint at request time. '
        'Generation uses the same two A800 GPUs, vLLM TP2, non-thinking and aligned prompts. '
        'Val100 respondents are fixed. All results are exploratory, with pointwise intervals and one training seed.','',
        '## Fixed selector histories, greedy terminal scoring','',
        '| Selector | SFT scorer RMSE | RL400 scorer RMSE |',
        '|---|---:|---:|']
    matrix=[]
    for selector,mode in [('SFT','score_sft'),('RL400','score_rl')]:
        row=[values[model][mode]['macro_RMSE_raw'] for model in ['sft','rl400']];matrix.append(row)
        lines.append(f'| {selector} | {row[0]:.6f} | {row[1]:.6f} |')
    lines+=['','Only scoring is regenerated. Cached ASK tokens are validated against the real selected answers; '
            'neither the terminal source prediction nor gold is present in scoring prompts.','',
            'Paired differences (negative favors the first named RL change):','']
    for key,value in summary['paired'].items():
        if key=='val_sampling':continue
        lines.append(f'- {value["difference_direction"]}: delta RMSE '
                     f'{value["delta_macro_RMSE_raw"]:.6f}, CI95 {value["delta_macro_RMSE_raw_CI95"]}.')
    lines+=['','## Fresh autonomous Val100: greedy versus sampling','',
            '| Model | Greedy RMSE | Sampling T0.7 K8 RMSE | Greedy MAE | Sampling MAE |','|---|---:|---:|---:|---:|']
    for model in ['sft','rl400']:
        g=values[model]['val_greedy'];s=values[model]['val_sampling']
        lines.append(f'| {model} | {g["macro_RMSE_raw"]:.6f} | {s["macro_RMSE_raw"]:.6f} | '
                     f'{g["macro_MAE_raw"]:.6f} | {s["macro_MAE_raw"]:.6f} |')
    pair=summary['paired']['val_sampling']
    lines+=['',f'Paired RL400 minus SFT sampling delta RMSE: {pair["delta_macro_RMSE_raw"]:.6f}, '
            f'CI95 {pair["CI95_macro_RMSE_raw"]}. Bootstrap respondents while retaining all fixed repeats. '
            'RMSE averages repeat-specific metrics; no averaged predictions or Val oracle.','',
            '## Fixed Train32 headroom, K16','',
            '| Model | Greedy RMSE | Sample mean RMSE | Privileged oracle RMSE | Users with a better sample |',
            '|---|---:|---:|---:|---:|']
    for model in ['sft','rl400']:
        h=values[model]['headroom']
        lines.append(f'| {model} | {h["greedy"]["macro_RMSE_raw"]:.6f} | '
            f'{h["sampled"]["macro_RMSE_raw"]:.6f} | {h["privileged_oracle"]["macro_RMSE_raw"]:.6f} | '
            f'{h["respondents_with_any_sample_better_than_greedy"]}/{h["n"]} |')
    lines+=['','The oracle chooses a whole successful trajectory using true Train scoring reward. '
            'It is not deployable, not a Val result, and does not prove that a model can identify good trajectories.','',
            '## Matched-context token entropy','',
            '| Category | SFT entropy T0.7 | RL400 entropy T0.7 |','|---|---:|---:|']
    entropy={}
    for model,record in summary['conditional_entropy'].items():
        entropy[model]={}
        for category in ['item_id','score_value','structure']:
            rows=[r for r in record['rows'] if r['temperature']==.7 and r['category']==category]
            entropy[model][category]=sum(r['tokens']*r['mean_entropy'] for r in rows)/sum(r['tokens'] for r in rows)
    for category in ['item_id','score_value','structure']:
        lines.append(f'| {category} | {entropy["sft"][category]:.6f} | {entropy["rl400"][category]:.6f} |')
    lines+=['','Exact full-vocabulary conditional entropy is measured using HF SDPA/bfloat16 on the same '
            '16 Val users, two histories per user, for each model. This is token entropy, not a predictive '
            'score interval or 42-choice entropy, and does not by itself establish calibration or collapse.','',
            '## Resources and reproducibility','',
            f'Actual generation calls: {runtime["total_generation_calls"]}; prompt tokens: '
            f'{runtime["total_prompt_tokens"]}; completion tokens: {runtime["total_completion_tokens"]}; API cost: 0. '
            'Forward-only entropy probes are counted separately in summary.json. Full allocated GPU time '
            'includes export, startup and both probe stages; see pipeline state and Slurm timestamps.','',
            'No Test users or training changes are involved. Private trajectories remain under '+str(root)+'.','',
            'Recompute summaries without model calls:','',
            '```bash','PYTHONPATH=src python3 '
            'scripts/run_grpo_diagnostics.py --root '+str(root)+' --stage summarize','```']
    (output/'results.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    matrix=np.array(matrix);ax=axes[0];image=ax.imshow(matrix,cmap='Blues')
    ax.set(xticks=[0,1],xticklabels=['SFT scorer','RL400 scorer'],yticks=[0,1],
        yticklabels=['SFT selector','RL400 selector'],title='Val100 cross-scoring RMSE')
    for i in range(2):
        for j in range(2):ax.text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',
                                  color='white' if matrix[i,j]>matrix.mean() else 'black')
    fig.colorbar(image,ax=ax,shrink=.7)
    ax=axes[1];x=np.arange(2)
    for delta,mode,label in [(-.18,'val_greedy','Greedy'),(.18,'val_sampling','T0.7, K8 mean')]:
        ax.bar(x+delta,[values[m][mode]['macro_RMSE_raw'] for m in ['sft','rl400']],width=.35,label=label)
    ax.set(xticks=x,xticklabels=['SFT','RL400'],ylabel='Macro RMSE',title='Fresh autonomous Val100');ax.legend(fontsize=8)
    ax=axes[2];x=np.arange(3)
    for delta,model in [(-.18,'sft'),(.18,'rl400')]:
        ax.bar(x+delta,[entropy[model][k] for k in ['item_id','score_value','structure']],width=.35,label=model)
    ax.set(xticks=x,xticklabels=['Item ID','Score value','Structure'],ylabel='Entropy (nats)',title='Same contexts, token entropy T0.7');ax.legend(fontsize=8)
    fig.savefig(output/'diagnostics.png',dpi=180);fig.savefig(output/'diagnostics.pdf');plt.close(fig)
