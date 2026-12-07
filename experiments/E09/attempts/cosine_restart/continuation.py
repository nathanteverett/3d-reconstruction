"""Exact E08 state transfer and a fresh cosine cycle with a short ramp."""
import copy
import math
from protocol import CONTROL, baseline_checkpoint
from checkpointing import restore_checkpoint

CHANGED_FIELDS = {
    'epochs', 'total_updates', 'initialization', 'learning_rate', 'learning_rate_schedule',
    'warmup_updates', 'baseline_run', 'baseline_checkpoint_sha256',
    'baseline_validation_rmse_mm', 'baseline_full_validation_rmse_mm', 'display_name',
    'question', 'comparison_budget', 'runtime_authorization', 'loss_coefficient_policy',
}


def continuation_rate(update, config):
    if not config['parent_updates'] < update <= config['total_updates']:
        raise ValueError('Update is outside the five additional epochs')
    local_update = update - config['parent_updates']
    total = config['continuation_updates']
    warmup = config['warmup_updates']
    if not 1 < warmup < total:
        raise ValueError('Ramp must fit within the additional training budget')
    floor = config['minimum_learning_rate']
    peak = config['learning_rate']
    if not 0 < floor < peak:
        raise ValueError('Cosine peak must exceed the positive terminal rate')
    if local_update <= warmup:
        return floor + (peak-floor)*(local_update-1)/(warmup-1)
    progress = (local_update-warmup)/(total-warmup)
    return floor + .5*(peak-floor)*(1+math.cos(math.pi*progress))


def restore_parent(model, optimizer, config, device):
    parent = baseline_checkpoint(config)
    for key, value in parent['config'].items():
        if key not in CHANGED_FIELDS and config[key] != value:
            raise ValueError('Continuation changed a frozen training choice: ' + key)
    if config['additional_epochs'] != 5 or config['epochs'] != config['parent_epochs'] + 5:
        raise ValueError('Only five additional epochs are authorized')
    state = parent['state']
    if (state['epoch'], state['update'], state['next_window']) != (5, 71615, 0):
        raise ValueError('Expected E08 at the completed epoch-five boundary')
    if config['parent_epochs'] != 5 or config['parent_updates'] != 71615 or config['total_updates'] != 143230:
        raise ValueError('Continuation update accounting differs from the completed parent')
    if any(group['lr'] != config['minimum_learning_rate'] for group in parent['optimizer']['param_groups']):
        raise ValueError('The new cycle must start from the parent terminal rate')
    state = restore_checkpoint(CONTROL/'runs'/config['baseline_run']/'best.pt', model, optimizer,
                               parent['config'], device, parent['provenance'])
    state = copy.deepcopy(state)
    state['parent_active_seconds'] = state['active_seconds']
    state['active_seconds'] = 0.0
    state['input_artifact'] = None
    state.pop('completed', None)
    return state
