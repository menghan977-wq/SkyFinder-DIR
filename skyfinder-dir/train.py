import time
import argparse
import csv
import json
import logging
import random
import numpy as np
from tqdm import tqdm
import pandas as pd
from collections import defaultdict
from scipy.stats import gmean

import torch.nn as nn
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader

from resnet import resnet50
from loss import *
from datasets import SkyFinder
from reporting import generate_result_artifacts
from utils import *
from checkpointing import (load_checkpoint, training_config, capture_rng, restore_rng,
                           prepare_resume, read_history, history_complete)

import os
os.environ["KMP_WARNINGS"] = "FALSE"


parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
# imbalanced related
# LDS
parser.add_argument('--lds', action='store_true', default=False, help='whether to enable LDS')
parser.add_argument('--lds_kernel', type=str, default='gaussian',
                    choices=['gaussian', 'triang', 'laplace'], help='LDS kernel type')
parser.add_argument('--lds_ks', type=int, default=9, help='LDS kernel size: should be odd number')
parser.add_argument('--lds_sigma', type=float, default=1, help='LDS gaussian/laplace kernel sigma')
# FDS
parser.add_argument('--fds', action='store_true', default=False, help='whether to enable FDS')
parser.add_argument('--fds_kernel', type=str, default='gaussian',
                    choices=['gaussian', 'triang', 'laplace'], help='FDS kernel type')
parser.add_argument('--fds_ks', type=int, default=9, help='FDS kernel size: should be odd number')
parser.add_argument('--fds_sigma', type=float, default=1, help='FDS gaussian/laplace kernel sigma')
parser.add_argument('--start_update', type=int, default=0, help='which epoch to start FDS updating')
parser.add_argument('--start_smooth', type=int, default=1, help='which epoch to start using FDS to smooth features')
parser.add_argument('--bucket_num', type=int, default=79, help='number of 1C SkyFinder buckets')
parser.add_argument('--bucket_start', type=int, default=0, choices=[0],
                    help='first SkyFinder temperature bucket')
parser.add_argument('--fds_mmt', type=float, default=0.9, help='FDS momentum')

# re-weighting: SQRT_INV / INV
parser.add_argument('--reweight', type=str, default='none', choices=['none', 'sqrt_inv', 'inverse'], help='cost-sensitive reweighting scheme')
# two-stage training: RRT
parser.add_argument('--retrain_fc', action='store_true', default=False, help='whether to retrain last regression layer (regressor)')

# training/optimization related
parser.add_argument('--dataset', type=str, default='skyfinder', choices=['skyfinder'],
                    help='dataset name used in experiment/checkpoint names')
parser.add_argument('--data_dir', type=str, default='../data',
                    help='root containing paths from the image_path column')
parser.add_argument('--csv_path', type=str, default='./data/skyfinder.csv',
                    help='SkyFinder metadata CSV produced by data/preprocess_skyfinder.py')
parser.add_argument('--train_csv_path', type=str, default='',
                    help='optional train-only manifest, e.g. SMOTER/SMOGN output')
parser.add_argument('--model', type=str, default='resnet50', help='model name')
parser.add_argument('--store_root', type=str, default='checkpoint', help='root path for storing checkpoints, logs')
parser.add_argument('--store_name', type=str, default='', help='experiment store name')
parser.add_argument('--run_name', type=str, default='',
                    help='exact experiment directory name; bypasses automatic naming')
parser.add_argument('--overwrite', action='store_true',
                    help='replace an existing experiment directory')
parser.add_argument('--gpu', type=int, default=None)
parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'mps', 'cpu'],
                    help='training device; auto prefers CUDA, then MPS, then CPU')
parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'], help='optimizer type')
parser.add_argument('--loss', type=str, default='l1', choices=['mse', 'l1', 'focal_l1', 'focal_mse', 'huber'], help='training loss type')
parser.add_argument('--lr', type=float, default=1e-3, help='initial learning rate')
parser.add_argument('--epoch', type=int, default=90, help='number of epochs to train')
parser.add_argument('--momentum', type=float, default=0.9, help='optimizer momentum')
parser.add_argument('--weight_decay', type=float, default=1e-4, help='optimizer weight decay')
parser.add_argument('--schedule', type=int, nargs='*', default=[60, 80], help='lr schedule (when to drop lr by 10x)')
parser.add_argument('--batch_size', type=int, default=256, help='batch size')
parser.add_argument('--print_freq', type=int, default=10, help='logging frequency')
parser.add_argument('--img_size', type=int, default=224, help='image size used in training')
parser.add_argument('--workers', type=int, default=32, help='number of workers used in data loading')
parser.add_argument('--seed', type=int, default=0, help='training random seed')
# checkpoints
parser.add_argument('--resume', type=str, default='', help='checkpoint file path to resume training')
parser.add_argument('--allow_schedule_change', action='store_true',
                    help='explicitly permit different LR milestones for a continuation')
parser.add_argument('--pretrained', type=str, default='', help='checkpoint file path to load backbone weights')
parser.add_argument('--evaluate', action='store_true', help='evaluate only flag')
parser.add_argument('--statistical_baselines', action='store_true',
                    help='evaluate train-only statistical baselines and exit')
parser.add_argument('--baseline_output', type=str, default='./data/statistical_baseline_results.csv',
                    help='output CSV for statistical baseline metrics')

parser.set_defaults(augment=True)
args, unknown = parser.parse_known_args()

args.start_epoch, args.best_loss = 0, 1e5


def evaluate_statistical_baselines(csv_path, output_path):
    """Fit simple non-visual baselines on train only and evaluate val/test."""
    df = pd.read_csv(csv_path, dtype={'CamId': str})
    required = {'image_path', 'CamId', 'capture_date', 'TempM_C', 'split'}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing baseline columns: {sorted(missing)}")

    df = df.copy()
    df['capture_month'] = pd.to_datetime(
        df['capture_date'], errors='raise'
    ).dt.month
    train_df = df[df['split'] == 'train']
    if train_df.empty:
        raise ValueError('Training split is empty')

    global_mean = float(train_df['TempM_C'].mean())
    camera_means = train_df.groupby('CamId')['TempM_C'].mean().to_dict()
    camera_month_means = (
        train_df.groupby(['CamId', 'capture_month'])['TempM_C'].mean().to_dict()
    )

    results = []
    prediction_tables = []
    for split in ('val', 'test'):
        part = df[df['split'] == split].copy()
        if part.empty:
            raise ValueError(f'{split} split is empty')
        part['pred_train_mean'] = global_mean
        part['pred_camera_mean'] = part['CamId'].map(camera_means).fillna(global_mean)
        camera_month_keys = list(zip(part['CamId'], part['capture_month']))
        part['pred_camera_month_mean'] = [
            camera_month_means.get(key, np.nan) for key in camera_month_keys
        ]
        part['pred_camera_month_mean'] = (
            part['pred_camera_month_mean']
            .fillna(part['pred_camera_mean'])
            .fillna(global_mean)
        )

        for baseline, column in (
            ('train_mean', 'pred_train_mean'),
            ('camera_mean', 'pred_camera_mean'),
            ('camera_month_mean', 'pred_camera_month_mean'),
        ):
            scopes = [('overall', part)] + [
                (category, part[part['shot_category'] == category])
                for category in ('many', 'medium', 'few', 'zero')
            ]
            for scope, scoped_part in scopes:
                if scoped_part.empty:
                    continue
                error = scoped_part[column] - scoped_part['TempM_C']
                results.append({
                    'split': split,
                    'scope': scope,
                    'baseline': baseline,
                    'sample_count': len(scoped_part),
                    'mae_c': float(error.abs().mean()),
                    'rmse_c': float(np.sqrt(np.mean(np.square(error)))),
                    'bias_c': float(error.mean()),
                })

        if split == 'test':
            prediction_tables.append(part[[
                'image_path', 'CamId', 'capture_date', 'TempM_C', 'bin_id',
                'shot_category', 'pred_train_mean', 'pred_camera_mean',
                'pred_camera_month_mean',
            ]])

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)
    predictions_path = os.path.join(
        os.path.dirname(output_path), 'statistical_baseline_test_predictions.csv'
    )
    pd.concat(prediction_tables, ignore_index=True).to_csv(
        predictions_path, index=False
    )
    print(results_df.to_string(index=False))
    print(f'Statistical baseline metrics: {output_path}')
    print(f'Test predictions: {predictions_path}')


if __name__ == '__main__' and args.statistical_baselines:
    evaluate_statistical_baselines(args.csv_path, args.baseline_output)
    raise SystemExit(0)


def resolve_device(name):
    if name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    if name == 'mps' and not (
        hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    ):
        raise RuntimeError('MPS was requested but is unavailable')
    return torch.device(name)


def initialize_runtime():
    global device, tb_logger, print
    device = resolve_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)


    if args.run_name:
        args.store_name = args.run_name
    else:
        if len(args.store_name):
            args.store_name = f'_{args.store_name}'
        if not args.lds and args.reweight != 'none':
            args.store_name += f'_{args.reweight}'
        if args.lds:
            args.store_name += f'_lds_{args.lds_kernel[:3]}_{args.lds_ks}'
            if args.lds_kernel in ['gaussian', 'laplace']:
                args.store_name += f'_{args.lds_sigma}'
        if args.fds:
            args.store_name += f'_fds_{args.fds_kernel[:3]}_{args.fds_ks}'
            if args.fds_kernel in ['gaussian', 'laplace']:
                args.store_name += f'_{args.fds_sigma}'
            args.store_name += f'_{args.start_update}_{args.start_smooth}_{args.fds_mmt}'
        if args.retrain_fc:
            args.store_name += f'_retrain_fc'
        args.store_name = f"{args.dataset}_{args.model}{args.store_name}_{args.optimizer}_{args.loss}_{args.lr}_{args.batch_size}"

    prepare_folders(args)

    logging.root.handlers = []
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(args.store_root, args.store_name, 'training.log')),
            logging.StreamHandler()
        ])
    print = logging.info
    print(f"Args: {args}")
    print(f"Store name: {args.store_name}")

    try:
        from tensorboard_logger import Logger
        tb_logger = Logger(logdir=os.path.join(args.store_root, args.store_name), flush_secs=2)
    except ImportError:
        class _NoOpLogger:
            def log_value(self, *unused_args, **unused_kwargs):
                pass
        tb_logger = _NoOpLogger()
        print('tensorboard_logger is unavailable; continuing without TensorBoard logging')


def main():
    print(f"Training device: {device}")
    if args.gpu is not None:
        print(f"Use GPU: {args.gpu} for training")

    # Data
    print('=====> Preparing data...')
    print(f"File (.csv): {args.csv_path}")
    df = pd.read_csv(args.csv_path, dtype={'CamId': str})
    df_train, df_val, df_test = df[df['split'] == 'train'], df[df['split'] == 'val'], df[df['split'] == 'test']
    evaluation_train_bins = df_train['bin_id'].astype(int)
    if args.train_csv_path:
        print(f"Train manifest (.csv): {args.train_csv_path}")
        df_train = pd.read_csv(args.train_csv_path, dtype={'CamId': str})
        if 'split' in df_train and not (df_train['split'] == 'train').all():
            raise ValueError('train_csv_path must contain train rows only')

    train_dataset = SkyFinder(image_root=args.data_dir, df=df_train, img_size=args.img_size, split='train',
                              reweight=args.reweight, lds=args.lds, lds_kernel=args.lds_kernel, lds_ks=args.lds_ks, lds_sigma=args.lds_sigma)
    val_dataset = SkyFinder(image_root=args.data_dir, df=df_val, img_size=args.img_size, split='val')
    test_dataset = SkyFinder(image_root=args.data_dir, df=df_test, img_size=args.img_size, split='test')

    pin_memory = device.type == 'cuda'
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin_memory, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=pin_memory, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=pin_memory, drop_last=False)
    print(f"Training data size: {len(train_dataset)}")
    print(f"Validation data size: {len(val_dataset)}")
    print(f"Test data size: {len(test_dataset)}")

    # Model
    print('=====> Building model...')
    model = resnet50(fds=args.fds, bucket_num=args.bucket_num, bucket_start=args.bucket_start,
                     start_update=args.start_update, start_smooth=args.start_smooth,
                     kernel=args.fds_kernel, ks=args.fds_ks, sigma=args.fds_sigma, momentum=args.fds_mmt)
    model = model.to(device)
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    # evaluate only
    if args.evaluate:
        assert args.resume, 'Specify a trained model using [args.resume]'
        checkpoint = load_checkpoint(args.resume)
        load_model_state(model, checkpoint['state_dict'], strict=False)
        print(f"===> Checkpoint '{args.resume}' loaded (epoch [{checkpoint['epoch']}]), testing...")
        test_metrics = validate(
            test_loader,
            model,
            train_bins=evaluation_train_bins,
            prefix='Test',
            prediction_output=output_path('test_predictions.csv'),
        )
        write_metrics(test_metrics)
        return

    if args.retrain_fc:
        assert args.reweight != 'none' and args.pretrained
        print('===> Retrain last regression layer only!')
        for name, param in model.named_parameters():
            if 'fc' not in name and 'linear' not in name:
                param.requires_grad = False

    # Loss and optimizer
    if not args.retrain_fc:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr) if args.optimizer == 'adam' else \
            torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    else:
        # optimize only the last linear layer
        parameters = list(filter(lambda p: p.requires_grad, model.parameters()))
        names = [name for name, value in core_model(model).named_parameters()
                 if value.requires_grad]
        assert 1 <= len(parameters) <= 2  # fc.weight, fc.bias
        print(f'===> Only optimize parameters: {names}')
        optimizer = torch.optim.Adam(parameters, lr=args.lr) if args.optimizer == 'adam' else \
            torch.optim.SGD(parameters, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    if args.pretrained:
        checkpoint = load_checkpoint(args.pretrained)
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in checkpoint['state_dict'].items():
            if k.startswith('module.'):
                k = k[len('module.'):]
            if 'linear' not in k and 'fc' not in k:
                new_state_dict[k] = v
        core_model(model).load_state_dict(new_state_dict, strict=False)
        print(f'===> Pretrained weights found in total: [{len(list(new_state_dict.keys()))}]')
        print(f'===> Pre-trained model loaded: {args.pretrained}')

    run_config = training_config(args)
    best_epoch = 0
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"===> Loading checkpoint '{args.resume}'")
            checkpoint = load_checkpoint(args.resume)
            best_epoch = prepare_resume(checkpoint, args.resume, output_path(''), args)
            args.start_epoch = checkpoint['epoch']
            args.best_loss = checkpoint['best_loss']
            load_model_state(model, checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            if 'rng_state' in checkpoint:
                restore_rng(checkpoint['rng_state'])
            print(f"===> Loaded checkpoint '{args.resume}' (Epoch [{checkpoint['epoch']}])")
        else:
            raise FileNotFoundError(f"No checkpoint found at '{args.resume}'")

    cudnn.benchmark = True

    for epoch in range(args.start_epoch, args.epoch):
        adjust_learning_rate(optimizer, epoch, args)
        train_loss = train(train_loader, model, optimizer, epoch)
        val_metrics = validate(val_loader, model, train_bins=evaluation_train_bins)
        val_loss_mse = val_metrics['overall']['mse']
        val_loss_l1 = val_metrics['overall']['l1']
        val_loss_gmean = val_metrics['overall']['gmean']
        append_training_history(epoch, optimizer, train_loss, val_metrics)

        loss_metric = val_loss_mse if args.loss == 'mse' else val_loss_l1
        is_best = loss_metric < args.best_loss
        if is_best:
            best_epoch = epoch + 1
        args.best_loss = min(loss_metric, args.best_loss)
        print(f"Best {'L1' if 'l1' in args.loss else 'MSE'} Loss: {args.best_loss:.3f}")
        history = read_history(output_path('training_history.csv'))
        saved_args = vars(args).copy()
        for path_key in ('csv_path', 'train_csv_path', 'data_dir'):
            if saved_args[path_key]:
                saved_args[path_key] = os.path.abspath(saved_args[path_key])
        save_checkpoint(args, {
            'epoch': epoch + 1,
            'model': args.model,
            'best_loss': args.best_loss,
            'state_dict': core_model(model).state_dict(),
            'optimizer': optimizer.state_dict(),
            'format_version': 2,
            'best_epoch': best_epoch,
            'training_config': run_config,
            'training_args': saved_args,
            'training_history': history,
            'history_complete': history_complete(history, epoch + 1),
            'rng_state': capture_rng(),
        }, is_best)
        print(f"Epoch #{epoch}: Train loss [{train_loss:.4f}]; "
              f"Val loss: MSE [{val_loss_mse:.4f}], L1 [{val_loss_l1:.4f}], G-Mean [{val_loss_gmean:.4f}]")

        tb_logger.log_value('train_loss', train_loss, epoch)
        tb_logger.log_value('val_loss_mse', val_loss_mse, epoch)
        tb_logger.log_value('val_loss_l1', val_loss_l1, epoch)
        tb_logger.log_value('val_loss_gmean', val_loss_gmean, epoch)

    # test with best checkpoint
    print("=" * 120)
    print("Test best model on testset...")
    checkpoint = load_checkpoint(f"{args.store_root}/{args.store_name}/ckpt.best.pth.tar")
    load_model_state(model, checkpoint['state_dict'])
    print(f"Loaded best model, epoch {checkpoint['epoch']}, best val loss {checkpoint['best_loss']:.4f}")
    test_metrics = validate(
        test_loader,
        model,
        train_bins=evaluation_train_bins,
        prefix='Test',
        prediction_output=output_path('test_predictions.csv'),
    )
    test_loss_mse = test_metrics['overall']['mse']
    test_loss_l1 = test_metrics['overall']['l1']
    test_loss_gmean = test_metrics['overall']['gmean']
    print(f"Test loss: MSE [{test_loss_mse:.4f}], L1 [{test_loss_l1:.4f}], G-Mean [{test_loss_gmean:.4f}]\nDone")
    write_metrics(test_metrics)


def core_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def load_model_state(model, state_dict, strict=True):
    """Load checkpoints made with or without DataParallel."""
    normalized = {
        key[len('module.'):] if key.startswith('module.') else key: value
        for key, value in state_dict.items()
    }
    return core_model(model).load_state_dict(normalized, strict=strict)


def output_path(filename):
    return os.path.join(args.store_root, args.store_name, filename)


def append_training_history(epoch, optimizer, train_loss, val_metrics):
    """Append one machine-readable row without changing training behavior."""
    row = {
        'epoch': epoch + 1,
        'learning_rate': optimizer.param_groups[0]['lr'],
        'train_loss': float(train_loss),
    }
    for scope in ('overall', 'many', 'medium', 'few', 'zero'):
        values = val_metrics[scope]
        row[f'val_{scope}_mse'] = values['mse']
        row[f'val_{scope}_mae'] = values['l1']
        row[f'val_{scope}_gmean'] = values['gmean']

    path = output_path('training_history.csv')
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_metrics(metrics):
    path = output_path('test_metrics.json')
    payload = {
        'run_name': args.store_name,
        'method': args.store_name,
        'metrics': metrics,
        'args': vars(args),
    }
    with open(path, 'w') as handle:
        json.dump(payload, handle, indent=2)
    print(f'Test metrics: {path}')
    artifacts = generate_result_artifacts(
        os.path.join(args.store_root, args.store_name)
    )
    for artifact in artifacts:
        print(f'Result artifact: {artifact}')


def train(train_loader, model, optimizer, epoch):
    batch_time = AverageMeter('Time', ':6.2f')
    data_time = AverageMeter('Data', ':6.4f')
    losses = AverageMeter(f'Loss ({args.loss.upper()})', ':.3f')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses],
        prefix="Epoch: [{}]".format(epoch)
    )

    model.train()
    end = time.time()
    for idx, (inputs, targets, weights, bin_ids) in enumerate(train_loader):
        data_time.update(time.time() - end)
        inputs, targets, weights, bin_ids = \
            inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True), \
            weights.to(device, non_blocking=True), bin_ids.to(device, non_blocking=True)
        if args.fds:
            outputs, _ = model(inputs, bin_ids, epoch)
        else:
            outputs = model(inputs, targets, epoch)

        loss = globals()[f"weighted_{args.loss}_loss"](outputs, targets, weights)
        assert not (np.isnan(loss.item()) or loss.item() > 1e6), f"Loss explosion: {loss.item()}"

        losses.update(loss.item(), inputs.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()
        if idx % args.print_freq == 0:
            progress.display(idx)

    if args.fds and epoch >= args.start_update:
        print(f"Create Epoch [{epoch}] features of all training data...")
        encodings, labels = [], []
        with torch.no_grad():
            for (inputs, _, _, bin_ids) in tqdm(train_loader):
                inputs = inputs.to(device, non_blocking=True)
                bin_ids = bin_ids.to(device, non_blocking=True)
                outputs, feature = model(inputs, bin_ids, epoch)
                encodings.extend(feature.data.squeeze().cpu().numpy())
                labels.extend(bin_ids.data.squeeze().cpu().numpy())

        encodings = torch.from_numpy(np.vstack(encodings)).to(device)
        labels = torch.from_numpy(np.hstack(labels)).to(device)
        unwrapped_model = core_model(model)
        unwrapped_model.FDS.update_last_epoch_stats(epoch)
        unwrapped_model.FDS.update_running_stats(encodings, labels, epoch)

    return losses.avg


def validate(val_loader, model, train_bins=None, prefix='Val',
             prediction_output=None):
    batch_time = AverageMeter('Time', ':6.3f')
    losses_mse = AverageMeter('Loss (MSE)', ':.3f')
    losses_l1 = AverageMeter('Loss (L1)', ':.3f')
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, losses_mse, losses_l1],
        prefix=f'{prefix}: '
    )

    criterion_mse = nn.MSELoss()
    criterion_l1 = nn.L1Loss()
    criterion_gmean = nn.L1Loss(reduction='none')

    model.eval()
    losses_all = []
    preds, labels, bins = [], [], []
    with torch.no_grad():
        end = time.time()
        for idx, (inputs, targets, _, bin_ids) in enumerate(val_loader):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(inputs)

            preds.extend(outputs.data.cpu().numpy())
            labels.extend(targets.data.cpu().numpy())
            bins.extend(bin_ids.numpy())

            loss_mse = criterion_mse(outputs, targets)
            loss_l1 = criterion_l1(outputs, targets)
            loss_all = criterion_gmean(outputs, targets)
            losses_all.extend(loss_all.cpu().numpy())

            losses_mse.update(loss_mse.item(), inputs.size(0))
            losses_l1.update(loss_l1.item(), inputs.size(0))

            batch_time.update(time.time() - end)
            end = time.time()
            if idx % args.print_freq == 0:
                progress.display(idx)

        shot_dict = shot_metrics(
            np.hstack(preds), np.hstack(labels), np.hstack(bins), train_bins
        )
        loss_gmean = gmean(np.hstack(losses_all), axis=None).astype(float)
        print(f" * Overall: MSE {losses_mse.avg:.3f}\tL1 {losses_l1.avg:.3f}\tG-Mean {loss_gmean:.3f}")
        print(f" * Many: MSE {shot_dict['many']['mse']:.3f}\t"
              f"L1 {shot_dict['many']['l1']:.3f}\tG-Mean {shot_dict['many']['gmean']:.3f}")
        print(f" * Medium: MSE {shot_dict['medium']['mse']:.3f}\t"
              f"L1 {shot_dict['medium']['l1']:.3f}\tG-Mean {shot_dict['medium']['gmean']:.3f}")
        print(f" * Few: MSE {shot_dict['few']['mse']:.3f}\t"
              f"L1 {shot_dict['few']['l1']:.3f}\tG-Mean {shot_dict['few']['gmean']:.3f}")
        print(f" * Zero: MSE {shot_dict['zero']['mse']:.3f}\t"
              f"L1 {shot_dict['zero']['l1']:.3f}\tG-Mean {shot_dict['zero']['gmean']:.3f}")

    metrics = {
        'overall': {
            'mse': float(losses_mse.avg),
            'l1': float(losses_l1.avg),
            'gmean': float(loss_gmean),
        }
    }
    metrics.update({key: dict(value) for key, value in shot_dict.items()})
    if prediction_output:
        write_predictions(
            prediction_output,
            val_loader,
            np.hstack(preds),
            np.hstack(labels),
            np.hstack(bins),
            train_bins,
        )
    return metrics


def write_predictions(path, loader, preds, labels, bins, train_bins):
    """Write one row per evaluated image in deterministic loader order."""
    frame = loader.dataset.df.reset_index(drop=True).copy()
    if len(frame) != len(preds):
        raise RuntimeError(
            f'Prediction count ({len(preds)}) does not match dataset ({len(frame)})'
        )

    train_count_by_bin = np.bincount(
        np.asarray(train_bins).astype(int), minlength=79
    )
    categories = []
    for bin_id in np.asarray(bins).astype(int):
        count = int(train_count_by_bin[bin_id])
        if count > 100:
            categories.append('many')
        elif count >= 20:
            categories.append('medium')
        elif count >= 1:
            categories.append('few')
        else:
            categories.append('zero')

    predictions = np.asarray(preds, dtype=np.float64).reshape(-1)
    targets = np.asarray(labels, dtype=np.float64).reshape(-1)
    error = predictions - targets
    output = pd.DataFrame({
        'image_path': frame['image_path'],
        'CamId': frame['CamId'] if 'CamId' in frame else '',
        'capture_date': frame['capture_date'] if 'capture_date' in frame else '',
        'target_temperature_c': targets,
        'predicted_temperature_c': predictions,
        'error_c': error,
        'absolute_error_c': np.abs(error),
        'squared_error_c2': np.square(error),
        'bin_id': np.asarray(bins).astype(int).reshape(-1),
        'train_bin_count': [
            int(train_count_by_bin[bin_id])
            for bin_id in np.asarray(bins).astype(int).reshape(-1)
        ],
        'shot_category': categories,
    })
    output.to_csv(path, index=False)
    print(f'Test predictions: {path}')


def shot_metrics(preds, labels, test_bins, train_bins, many_shot_thr=100, low_shot_thr=20):
    train_bins = np.asarray(train_bins).astype(int)
    test_bins = np.asarray(test_bins).astype(int)

    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
        labels = labels.detach().cpu().numpy()
    elif isinstance(preds, np.ndarray):
        pass
    else:
        raise TypeError(f'Type ({type(preds)}) of predictions not supported')

    train_count_by_bin = np.bincount(train_bins, minlength=79)
    errors = {key: [] for key in ('many', 'medium', 'few', 'zero')}
    squared_errors = {key: [] for key in errors}

    for bin_id in np.unique(test_bins):
        count = int(train_count_by_bin[bin_id])
        if count > many_shot_thr:
            category = 'many'
        elif count >= low_shot_thr:
            category = 'medium'
        elif count >= 1:
            category = 'few'
        else:
            category = 'zero'
        mask = test_bins == bin_id
        absolute = np.abs(preds[mask] - labels[mask])
        errors[category].extend(absolute.tolist())
        squared_errors[category].extend(((preds[mask] - labels[mask]) ** 2).tolist())

    shot_dict = defaultdict(dict)
    for category in ('many', 'medium', 'few', 'zero'):
        if errors[category]:
            shot_dict[category]['mse'] = float(np.mean(squared_errors[category]))
            shot_dict[category]['l1'] = float(np.mean(errors[category]))
            shot_dict[category]['gmean'] = float(gmean(errors[category], axis=None))
        else:
            shot_dict[category]['mse'] = float('nan')
            shot_dict[category]['l1'] = float('nan')
            shot_dict[category]['gmean'] = float('nan')
    return shot_dict


if __name__ == '__main__':
    initialize_runtime()
    main()
