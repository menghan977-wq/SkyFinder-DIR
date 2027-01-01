"""Complete epoch snapshots, atomic publication, and safe resume branches."""
import csv
import hashlib
import logging
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch

CONFIG_KEYS = (
    'model', 'optimizer', 'loss', 'lr', 'schedule', 'momentum', 'weight_decay',
    'batch_size', 'img_size', 'seed', 'workers', 'device', 'gpu', 'reweight',
    'lds', 'lds_kernel', 'lds_ks', 'lds_sigma', 'fds', 'fds_kernel', 'fds_ks',
    'fds_sigma', 'start_update', 'start_smooth', 'bucket_num', 'bucket_start',
    'fds_mmt', 'retrain_fc',
)


def load_checkpoint(path):
    # Trusted project files include Python/NumPy RNG states, not just tensors.
    return torch.load(path, map_location='cpu', weights_only=False)


def training_config(args):
    config = {key: getattr(args, key) for key in CONFIG_KEYS}
    for key in ('csv_path', 'train_csv_path'):
        path = getattr(args, key)
        config[key + '_sha256'] = hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
    return config


def capture_rng():
    state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
        state['mps'] = torch.mps.get_rng_state()
    return state


def restore_rng(state):
    if 'cuda' in state and (not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count()):
        raise ValueError('Resume requires the same number of CUDA devices')
    if 'mps' in state and not torch.backends.mps.is_available():
        raise ValueError('Resume checkpoint requires MPS')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state:
        torch.cuda.set_rng_state_all(state['cuda'])
    if 'mps' in state:
        torch.mps.set_rng_state(state['mps'])


def atomic_alias(source, destination):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        return
    temporary = destination.with_name(destination.name + '.tmp')
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
    except OSError:
        shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def save_epoch(root, state, is_best, prefix=''):
    root = Path(root)
    (root / 'epochs').mkdir(exist_ok=True)
    snapshot = root / 'epochs' / f'{prefix}epoch_{state["epoch"]:04d}.pth.tar'
    if snapshot.exists():
        raise FileExistsError(f'Epoch snapshot already exists: {snapshot}; use a new run_name to branch')
    temporary = snapshot.with_name(snapshot.name + '.tmp')
    with temporary.open('wb') as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, snapshot)
    atomic_alias(snapshot, root / f'{prefix}ckpt.pth.tar')
    if is_best:
        atomic_alias(snapshot, root / f'{prefix}ckpt.best.pth.tar')


def read_history(path):
    if not Path(path).exists():
        return []
    with open(path, newline='') as handle:
        return list(csv.DictReader(handle))


def write_history(path, rows):
    path = Path(path)
    if not rows:
        path.unlink(missing_ok=True)
        return
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def history_complete(rows, epoch):
    return [int(row['epoch']) for row in rows] == list(range(1, epoch + 1))


def prepare_resume(checkpoint, resume_path, destination, args):
    """Validate, then restore the selected epoch's historical best and history."""
    destination, resume_path = Path(destination), Path(resume_path)
    epoch = checkpoint['epoch']
    if not 0 < epoch <= args.epoch:
        raise ValueError(f'Checkpoint epoch {epoch} exceeds target budget {args.epoch}')
    if checkpoint.get('training_config'):
        current = training_config(args)
        changed = [key for key, value in checkpoint['training_config'].items() if current.get(key) != value]
        if getattr(args, 'allow_schedule_change', False):
            changed = [key for key in changed if key != 'schedule']
        if changed:
            raise ValueError('Resume configuration differs: ' + ', '.join(changed))
        if checkpoint['training_config']['schedule'] != current['schedule']:
            logging.warning('LR schedule explicitly changed; continuation is not equivalent to the original uninterrupted schedule')
    else:
        logging.warning('Legacy checkpoint lacks frozen config/RNG; exact stochastic continuation cannot be guaranteed')
    existing_epochs = list((destination / 'epochs').glob('epoch_*.pth.tar'))
    existing_history = read_history(destination / 'training_history.csv')
    source = resume_path.parent.parent if resume_path.parent.name == 'epochs' else resume_path.parent
    if destination.resolve() != source.resolve() and (
            existing_epochs or existing_history or (destination/'ckpt.pth.tar').exists()):
        raise ValueError('Branch destination contains an existing run; choose a new run_name')
    if any(int(p.name.split('_')[1].split('.')[0]) > epoch for p in existing_epochs):
        raise ValueError('Later checkpoints exist: use a new run_name to branch from an earlier epoch')
    # One appended history row may survive a crash immediately before saving the
    # next snapshot. Truncate only this uncommitted row; preserve genuine branches.
    later = [int(row['epoch']) for row in existing_history if int(row['epoch']) > epoch]
    if later and later != [epoch + 1]:
        raise ValueError('Later training history exists: use a new run_name to branch')
    history = checkpoint.get('training_history')
    if history is None:
        history = [row for row in read_history(source / 'training_history.csv') if int(row['epoch']) <= epoch]
    if checkpoint.get('format_version') == 2:
        if 'rng_state' not in checkpoint:
            raise ValueError('Complete checkpoint lacks RNG state')
        if checkpoint.get('history_complete', True) and not history_complete(history, epoch):
            raise ValueError('Checkpoint history is incomplete')
    best_epoch = checkpoint.get('best_epoch')
    best_path = source / 'epochs' / f'epoch_{best_epoch:04d}.pth.tar' if best_epoch else source / 'ckpt.best.pth.tar'
    if best_epoch == epoch:
        best_path = resume_path
    if not best_path.exists():
        raise FileNotFoundError(f'Missing historical best: {best_path}; retain the complete run directory')
    best = load_checkpoint(best_path)
    if best['epoch'] > epoch or not np.isclose(best['best_loss'], checkpoint['best_loss']):
        raise ValueError('Historical best checkpoint does not match selected epoch')
    best_epoch = best['epoch']
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'epochs').mkdir(exist_ok=True)
    for previous in sorted((source / 'epochs').glob('epoch_*.pth.tar')):
        previous_epoch = int(previous.name.split('_')[1].split('.')[0])
        target = destination / 'epochs' / previous.name
        if previous_epoch <= epoch and not target.exists():
            atomic_alias(previous, target)
    selected = destination / 'epochs' / f'epoch_{epoch:04d}.pth.tar'
    if not selected.exists():
        atomic_alias(resume_path, selected)
    best_destination = destination / 'epochs' / f'epoch_{best_epoch:04d}.pth.tar'
    if not best_destination.exists():
        atomic_alias(best_path, best_destination)
    atomic_alias(best_destination, destination / 'ckpt.best.pth.tar')
    write_history(destination / 'training_history.csv', history)
    return best_epoch
