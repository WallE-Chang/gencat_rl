"""Reward component metrics shared by online training and historical replay."""
import math
import statistics


REWARD_FIELDS = (
    'score_loss', 'score_penalty', 'score_reward', 'question_cost',
    'protocol_penalty', 'failure_adjustment', 'reward',
    'questions_asked', 'invalid_actions',
    'applied_question_cost', 'question_bonus', 'accuracy_qualified', 'min_score_reward',
)


def reward_extra_info(info):
    """Keep component names distinct from verl's own rollout fields."""
    return {f'gencat_{key}': info[key] for key in REWARD_FIELDS}


def reward_component_metrics(non_tensor_batch):
    """Aggregate the exact batch passed to the native verl metric collector."""
    if 'gencat_reward' not in non_tensor_batch:
        return {}
    metrics = {}
    for key in REWARD_FIELDS:
        values = [float(v) for v in non_tensor_batch[f'gencat_{key}']]
        if not values or not all(math.isfinite(v) for v in values):
            raise ValueError(f'Empty or non-finite reward component: {key}')
        name = 'total' if key == 'reward' else key
        metrics[f'reward/{name}/mean'] = statistics.mean(values)
        metrics[f'reward/{name}/min'] = min(values)
        metrics[f'reward/{name}/max'] = max(values)
    for key in ('concentration_penalty','concentration_similarity','reward_before_concentration',
                'concentration_current_batch_similarity','concentration_history_similarity'):
        if f'gencat_{key}' in non_tensor_batch:
            values=[float(v) for v in non_tensor_batch[f'gencat_{key}']]
            if not all(math.isfinite(v) for v in values):raise ValueError('Invalid concentration reward metrics')
            for suffix,value in [('mean',statistics.mean(values)),('min',min(values)),('max',max(values))]:
                metrics[f'reward/{key}/{suffix}']=value
    return metrics
