"""Atomic local checkpoints preserve optimizer and exact epoch position."""
import os
from pathlib import Path
import torch


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def save_checkpoint(path, model, optimizer, state, config, device, provenance):
    path = Path(path)
    payload = {'model': cpu_tree(model.state_dict()), 'optimizer': cpu_tree(optimizer.state_dict()),
               'state': state, 'config': config, 'provenance': provenance,
               'torch_rng': torch.get_rng_state(),
               'mps_rng': torch.mps.get_rng_state().cpu() if device == 'mps' else None}
    temporary = path.with_suffix('.partial')
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def restore_checkpoint(path, model, optimizer, config, device, provenance):
    # Only this project's own local checkpoint files are accepted by the CLI.
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['config'] != config or saved['provenance'] != provenance:
        raise ValueError('Cannot resume with changed configuration, source, or data identity')
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng'])
    if device == 'mps':
        torch.mps.set_rng_state(saved['mps_rng'])
    return saved['state']
