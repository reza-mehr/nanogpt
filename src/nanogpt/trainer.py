
'''
This file contains the trainer code for the model.

Each run folder ('cfg.run_dir', by default 'runs/train_<preset>_<device>') holds:
- config.json, env.json: the full run configuration and the environment at the start (code version, software, hardware)
- results.csv: one row per evaluation, appended and flushed as training goes, trimmed on resume
- run.log: everything logged during the run, appended across resumes
- tb/: TensorBoard event files for live monitoring
- latest.pt, best.pt: training checkpoints (weights, optimizer and RNG states)
- report.md: written when the run completes; summary and fixed-seed samples first, then configuration and environment
- model.pt: written when the run completes; inference-only export of best.pt (bf16 weights, configs, tokenizer)

A fresh run into a folder that already holds files asks before clearing it (see 'prepare_run_dir').

'''

#%% Imports:

import os
import shutil
import time
from dataclasses import dataclass
from logging import Logger
import math

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist

from nanogpt.config import TrainConfig, HellaSwagConfig, config_record
from nanogpt.checkpoint import git_info, get_device_rng_state, load_checkpoint, save_checkpoint
from nanogpt.checkpoint import check_inference_checkpoint, save_inference_checkpoint
from nanogpt.data import TokenSplit, get_batch, get_batch_rand
from nanogpt.hellaswag import get_dataset, load_dataset, mk_dp_batches, eval_hellaswag
from nanogpt.generation import generate_text
from nanogpt.model import build_model
from nanogpt.optimizer import build_optimizer, set_learning_rate
from nanogpt.reporting import Col, append_row_csv, collect_env, load_json, load_rows_csv, prepare_run_dir, save_json
from nanogpt.reporting import setup_logger, table_section, truncate_rows_csv, truncate_samples_md, write_report
from nanogpt.tokenizers import build_tokenizer
from nanogpt.utils import autocast_ctx, matmul_precision_ctx, get_param_count, get_peak_flops
from nanogpt.distributed import DDPInfo, wrap_model

#%% Global variables:

# Columns of the summary table at the top of report.md:
SUMMARY_COLS = [Col('metric', 'metric'), Col('value', 'value')]

#%% Run state:

@dataclass
class RunState:
    '''Class to hold the logging tools and bookkeeping shared by the training loop functions.'''
    logger: Logger | None               # logger for the main process
    writer: SummaryWriter | None        # Tensorboard writer for the main process
    git: dict                           # commit, tag, dirty flag, diff, and untracked files to save to checkpoint
    tokenizer_meta: dict                # tokenizer metadata to save to checkpoint and to rebuild the tokenizer
    best_val: float                     # best smoothed validation loss so far
    mark_time: float                    # wall time when the current training interval started (after the last eval)
    mark_step: int                      # last step before the current training interval
    flops_util_per_token: float | None  # FLOPs per token for the model divided by peak FLOPs of the compute card

#%% Train functions:

def train(cfg: TrainConfig, train_data: TokenSplit, val_data: TokenSplit, tokenizer_meta: dict, stop_after: int | None = None):
    '''
    Function to run the loop to train a language model.

    Parameters
    ----------
    cfg: TrainConfig
        Configurations to use.
    train_data: TokenSplit
        Train data.
    val_data: TokenSplit
        Validation data.
    tokenizer_meta: dict
        Containing tokenizer metadata to include in the checkpoint.
    stop_after: int, optional
        Step to stop at for testing purposes. The default is None.

    Returns
    -------
    model: nn.Module
        Trained model.
    best_val: float
        Best smoothed loss value over validation data.

    Raises
    ------
    FileNotFoundError
        If cfg.resume is True but the checkpoint 'latest.pt' is missing.

    '''
    # Error handling:
    if cfg.resume and not (cfg.run_dir / 'latest.pt').exists():
        raise FileNotFoundError(f"No checkpoint to resume from: {cfg.run_dir / 'latest.pt'}")

    # Set up distributed data parallelism if requested:
    ddp = DDPInfo.setup(cfg.device)

    # Fix the random seed for reproducibility, per rank so the processes draw independent random batches:
    torch.manual_seed(cfg.seed + ddp.rank)

    # Prepare the run folder; a fresh run must not mix its records with an earlier run of the same name:
    if ddp.is_main and not cfg.resume: prepare_run_dir(cfg.run_dir, cfg.overwrite)

    # Initialization:
    with torch.device(ddp.device):
        model = build_model(cfg.model)
    optim = build_optimizer(model, cfg)
    latest = cfg.run_dir / 'latest.pt'              # path to the latest checkpoints
    start_step = 1                                  # first step to run, steps are 1-based
    best_val = float('inf')

    # Load the latest checkpoint if requested:
    if cfg.resume:
        start_step, best_val = load_checkpoint(latest, model, optim, ddp)
        start_step += 1

    # Logging and status reports to run on the main process only:
    state, writer = setup_io(cfg, model, ddp, tokenizer_meta, start_step, best_val)

    # Prep the HellaSwag dataset for evaluation if requested:
    hellaswag_dps = prep_hellaswag(cfg.hellaswag, ddp, tokenizer_meta, state)

    # Wrap the model in DDP object and compile it:
    model_wrapped = wrap_model(cfg, model, ddp)

    # Training loop:
    try:
        with matmul_precision_ctx(cfg):
            for step in range(start_step, cfg.max_iters+1):
                # Run a training step:
                lr, grad_norm = train_step(cfg, model_wrapped, train_data, optim, step, ddp, writer)

                # Evaluate, record metrics, and save checkpoints:
                evaluate_and_save(cfg, model, optim, step, train_data, val_data, lr, grad_norm, state, ddp, hellaswag_dps)

                # Emulate a crash for testing checkpoints:
                if stop_after is not None and step == stop_after:
                    if ddp.is_active: dist.barrier()    # wait for all ranks before finally tear-down
                    return model, state.best_val

            # No rank should close the process group while another still has collectives in flight:
            if ddp.is_active: dist.barrier()

    finally:
        del model_wrapped                               # explicitly remove reference to the DDP wrapper
        ddp.teardown()                                  # tear-down DDP process group
        if writer is not None: writer.close()           # flush event files, even on crash or early return

    # Records of the completed run:
    if ddp.is_main:
        write_run_report(cfg, model, state)
        write_inference_ckpt(cfg, state)

    return model, state.best_val


def setup_io(cfg: TrainConfig, model: nn.Module, ddp: DDPInfo, tokenizer_meta: dict, start_step: int, best_val: float = float('inf')):
    '''
    Function to construct the run-state object for the processes.

    Parameters
    ----------
    cfg: TrainConfig
            Configurations to use.
    model: nn.Module
        Constructed model.
    ddp: DDPInfo
        Distributed data parallelism instance.
    tokenizer_meta: dict
        Containing tokenizer metadata to include in the checkpoint.
    start_step: int
        Start step. Checkpoint step + 1 when 'cfg.resume' is True.
    best_val: float, optional
        Best validation loss. The default is float('inf') when 'cfg.resume' is False.

    Returns
    -------
    state: RunState
        Object storing run state for a process.
    writer: SummaryWriter
        Tensorboard summary writer utility.

    '''
    # Processes other than main do not write IO but still track their basic state:
    if not ddp.is_main:
        state = RunState(logger=None, writer=None, git=git_info(), tokenizer_meta=tokenizer_meta, best_val=best_val, mark_time=time.perf_counter(), mark_step=start_step - 1, flops_util_per_token=0.)
        return state, None

    # Logger:
    logger = setup_logger(cfg.run_dir, cfg.log_level)

    # Status update:
    logger.info(f"Built '{cfg.model.name}' model with {get_param_count(model)/1e6:.2f}M parameters.")

    vocab, mult, vocab_padded = cfg.model.vocab_size, cfg.model.vocab_size_padded, cfg.model.pad_vocab_to_multiple
    if vocab_padded > vocab:
        logger.info(f"Raised 'vocab_size' to a multiple of {mult}: {vocab} -> {vocab_padded}")

    grad_accum_iters = cfg.get_grad_accum_iters(ddp.world_size)
    if grad_accum_iters > 1:
        B, T, toks = cfg.batch_size, cfg.model.block_size, cfg.batch_tokens
        logger.info(f"Performing {grad_accum_iters} gradient accumulation iterations with {ddp.world_size} devices and (B, T) = ({B}, {T}) to realize {toks} tokens per batch.")

    # Drop the metrics and samples logged after the latest checkpoint if resuming:
    if cfg.resume:
        results_path = cfg.run_dir / 'results.csv'
        truncate_rows_csv(results_path, key='step', max_value=start_step - 1)
        truncate_samples_md(cfg.run_dir / 'samples.md', max_step=start_step - 1)
        logger.info(f"Resumed from step {start_step - 1}, best val loss {best_val:.4f}")
    else:
        # Record the configuration and the environment at the start of a fresh run:
        save_json(config_record(cfg), cfg.run_dir / 'config.json')
        save_json(collect_env(cfg.device, ddp.world_size), cfg.run_dir / 'env.json')

    # TensorBoard writer, created after resuming so it hides only the events logged after the checkpoint:
    writer = SummaryWriter(log_dir=cfg.run_dir / 'tb', purge_step=start_step)
    logger.info(f'TensorBoard: uv run tensorboard --logdir {cfg.run_dir / "tb"}')

    # Get FLOPs per token for the model normalized by the peak FLOPs:
    try:
        flops_per_token = model.get_flops_per_token(cfg.model.block_size)
        precision = 'bf16' if cfg.precision == 'mixed_bf16' else cfg.matmul_precision
        peak_flops = get_peak_flops(ddp.device, precision)
        flops_util_per_token = flops_per_token / peak_flops
    except (KeyError, ValueError) as e:
        flops_util_per_token = None
        logger.warning(f"MFU unavailable for the device: {e}")

    # Initialize 'samples.md' to save generated samples if requested:
    if cfg.sample_freq > 0 and not (cfg.run_dir / 'samples.md').exists():
        (cfg.run_dir / 'samples.md').write_text(
            f'## Interim Samples\n\nSeed {cfg.sample_seed}, temperature {cfg.sample_temp}, topk {cfg.sample_topk}, {cfg.sample_tokens} new tokens'
        )

    # Construct the run-state object for the main process:
    state = RunState(logger=logger, writer=writer, git=git_info(), tokenizer_meta=tokenizer_meta, best_val=best_val, mark_time=time.perf_counter(), mark_step=start_step - 1, flops_util_per_token=flops_util_per_token)

    return state, writer


def prep_hellaswag(cfg: HellaSwagConfig, ddp: DDPInfo, tokenizer_meta: dict, state: RunState):
    '''
    Function to download, tokenize, and split the HellaSwag dataset into batches.

    Parameters
    ----------
    cfg: HellaSwagConfig
        HellaSwag configurations.
    ddp: DDPInfo
        Distributed data parallelism instance.
    tokenizer_meta: dict
        Containing tokenizer metadata to include in the checkpoint.
    state: RunState
        Logging tools and bookkeeping.

    Returns
    -------
    dp_batches: list of tuples
        Each entry contains the tuple (x, mask, label). See hellaswag.py/mk_dp_batches() for details.

    '''
    if cfg.eval_freq == 0: return           # HellaSwag evaluation not requested

    # Download the dataset:
    if ddp.is_main: get_dataset(cfg.data_dir)
    if ddp.is_active: dist.barrier()        # all ranks wait for data download to complete

    # Initialization:
    tok = build_tokenizer(tokenizer_meta)

    # Load and batch data:
    df = load_dataset(f"{cfg.data_dir}/default/validation/0000.parquet")
    dp_batches = mk_dp_batches(df, tok, cfg.batch_size, cfg.batch_num, cfg.seed)

    # Update status:
    if ddp.is_main:
        state.logger.info(f"Downloaded and tokenized HellaSwag dataset: {len(dp_batches)} batches\n")

    return dp_batches


def train_step(cfg: TrainConfig, model: nn.Module, train_data: TokenSplit, optim: Optimizer, step: int, ddp: DDPInfo, writer: None | SummaryWriter = None):
    '''
    Function to run a single optimization step and log its training loss, learning rate, and gradient norm.

    Parameters
    ----------
    cfg: TrainConfig
        Configurations to use.
    model: nn.Module
        Model to train.
    train_data: TokenSplit
        Train data.
    optim: Optimizer
        Optimizer.
    step: int
        Current optimization step.
    ddp: DDPInfo
        Distributed data parallelism instance.
    writer: SummaryWriter, optional
        Tensorboard summary writer utility. The default is None.

    Returns
    -------
    lr: float
        Learning rate used in this step.
    grad_norm: float
        Gradient norm before clipping.

    '''
    # Learning rate according to the schedule:
    lr = set_learning_rate(optim, step, cfg)

    # Initialization:
    optim.zero_grad(set_to_none=True)
    loss_total = 0.                                 # becomes a tensor on the loss's device after the first sub-step
    grad_accum_iters = cfg.get_grad_accum_iters(ddp.world_size)

    # Loop over grad accumulation sub_steps:
    for substep in range(grad_accum_iters):
        # Signal to sync at this step (must go before the forward pass):
        if ddp.is_active: model.require_backward_grad_sync = (substep == grad_accum_iters-1)

        # Forward pass:
        xb, yb = get_batch(train_data, cfg, ddp, step-1, substep)   # steps are 1-based and batch generator is 0-based
        with autocast_ctx(cfg.device, cfg.precision):
            _, loss = model(xb, yb)

        # Loss computation:
        loss = loss / grad_accum_iters              # divide by number of sub-steps for correct reduction to mean
        loss_total += loss.detach()
        loss.backward()
    if ddp.is_active:
        dist.all_reduce(loss_total, op=dist.ReduceOp.SUM)
        loss_total /= ddp.world_size

    # Optimization step (clip large gradients to limit noisy batches' impact):
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optim.step()

    # Log training loss, learning rate, and gradient norm:
    if writer is not None:
        writer.add_scalar('train/loss', loss_total.item(), step)
        writer.add_scalar('train/lr', lr, step)
        writer.add_scalar('train/grad_norm', grad_norm.item(), step)

    return lr, grad_norm.item()


#%% Evaluation utilities:

def evaluate_and_save(cfg: TrainConfig, model: nn.Module, optim: Optimizer, step: int, train_data: TokenSplit, val_data: TokenSplit, lr: float, grad_norm: float, state: RunState, ddp: DDPInfo, hellaswag_dps: list | None):
    '''
    Function to estimate the smoothed losses, record them (log, TensorBoard, results.csv), and save checkpoints.

    Throughput covers only the training steps since the previous evaluation, so evaluation and checkpointing time
    does not dilute it.

    Parameters
    ----------
    cfg: TrainConfig
        Configurations to use.
    model: nn.Module
        Model being trained.
    optim: nn.optim
        Optimizer.
    step: int
        Current optimization step.
    train_data, val_data: TokenSplit
        Train and validation data.
    lr: float
        Learning rate of the current step.
    grad_norm: float
        Gradient norm of the current step, before clipping.
    state: RunState
        Logging tools and bookkeeping; 'best_val' and the interval marks are updated in place.
    ddp: DDPInfo
        Distributed data parallelism instance.
    hellaswag_dps: list of tuples
        Each entry contains the tuple (x, mask, label). See hellaswag.py/mk_dp_batches() for details.

    '''
    if not cfg.is_eval_step(step): return

    # Compute training time (excludes all evaluation below):
    if ddp.is_main: train_s = time.perf_counter() - state.mark_time

    # Peak GPU memory usage in GiB:
    gpu_mem = torch.cuda.max_memory_allocated(ddp.device) / 2**30 if ddp.is_main and cfg.device.startswith('cuda') else math.nan

    # Compute the smoothed losses over train and validation sets:
    losses = estimate_loss(cfg, model, train_data, val_data, ddp)
    train_loss, val_loss = losses['train'].item(), losses['val'].item()

    # Evaluate the model over HellaSwag dataset and compute the normalized accuracy:
    hellaswag_acc = eval_hellaswag(cfg, model, hellaswag_dps, ddp) if cfg.should_eval_hellaswag(step) else math.nan

    # Save the latest and potentially best checkpoints:
    _save_checkpoints(cfg, model, optim, step, val_loss, state, ddp)

    if not ddp.is_main: return              # logging, checkpointing, and status reports only on main process

    # Throughput and model FLOPs utilization (MFU) over the training interval since the last evaluation:
    tokens_per_step = cfg.batch_size * cfg.model.block_size * cfg.get_grad_accum_iters(ddp.world_size) * ddp.world_size
    tok_per_sec = (step - state.mark_step) * tokens_per_step / train_s
    if state.flops_util_per_token is None:
        mfu = math.nan
    else:
        mfu = state.flops_util_per_token * tok_per_sec / ddp.world_size * 100

    # Tensorboard logs:
    state.writer.add_scalar('eval/train_loss', train_loss, step)
    state.writer.add_scalar('eval/val_loss', val_loss, step)
    state.writer.add_scalar('eval/tok_per_sec', tok_per_sec, step)
    if not math.isnan(gpu_mem): state.writer.add_scalar('eval/gpu_mem', gpu_mem, step)
    if not math.isnan(mfu): state.writer.add_scalar('eval/mfu', mfu, step)
    if cfg.should_eval_hellaswag(step):
        state.writer.add_scalar('eval/hella_swag_acc', hellaswag_acc, step)

    # Status update:
    msg = f'step {step:5d} / {cfg.max_iters} | {train_s:.3f} sec | train {train_loss:.4f} | val {val_loss:.4f} | lr {lr:.2e} | norm {grad_norm:.4f} | {tok_per_sec:,.0f} tok/s'
    msg = msg + ( " | mem ---" if math.isnan(gpu_mem) else f" | mem {gpu_mem:.1f} GiB" )
    msg = msg + ( " | MFU ---" if math.isnan(mfu) else f" | MFU {mfu:.1f} %" )
    if cfg.hellaswag.eval_freq > 0:
        if cfg.should_eval_hellaswag(step): msg += f" | HellaSwag acc {hellaswag_acc:.4f}"
        else: msg += " | HellaSwag acc -----"
    state.logger.info(msg)

    # Generate samples from the model trained up to the current step:
    if cfg.is_sample_step(step):
        with (cfg.run_dir / 'samples.md').open('a') as file:
            file.write( samples_section(cfg, model, state, step) )

    # Append one row to the results file (flushed immediately, so it survives a crash):
    append_row_csv(dict(step=step, train_s=train_s, tokens=step * tokens_per_step, train=train_loss, val=val_loss, lr=lr, grad_norm=grad_norm, tok_per_sec=tok_per_sec, gpu_mem=gpu_mem, mfu=mfu, hellaswag_acc=hellaswag_acc),
                   cfg.run_dir / 'results.csv')

    # Start the next training interval after evaluation and checkpointing:
    state.mark_time, state.mark_step = time.perf_counter(), step
    if cfg.device.startswith('cuda'): torch.cuda.reset_peak_memory_stats(ddp.device)   # rank's GPU, not cuda:0


def _save_checkpoints(cfg: TrainConfig, model: nn.Module, optim: Optimizer, step: int, val_loss: float, state: RunState, ddp: DDPInfo):
    '''
    Function to save latest and best checkpoints.

    Parameters
    ----------
    cfg: TrainConfig
        Configurations to use.
    model: nn.Module
        Model being trained.
    optim: nn.optim
        Optimizer.
    step: int
        Current optimization step.
    val_loss: float
        Validation loss computed in evaluate_and_save().
    state: RunState
        Logging tools and bookkeeping; 'best_val' and the interval marks are updated in place.
    ddp: DDPInfo
        Distributed data parallelism instance.

    '''
    if not cfg.is_ckpt_step(step): return

    # Collect random number generator states to the main device to be stored in the checkpoint:
    if ddp.is_active:
        rng_state = [None] * ddp.world_size if ddp.is_main else None
        dist.gather_object(get_device_rng_state(ddp), rng_state, dst=0)
    else:
        rng_state = [get_device_rng_state(ddp)]

    if not ddp.is_main: return                  # only the main process writes checkpoints

    # Initialization:
    latest, best = cfg.run_dir / 'latest.pt', cfg.run_dir / 'best.pt'   # checkpoint paths
    best_checkpoint = (val_loss < state.best_val)
    if best_checkpoint: state.best_val = val_loss

    # Save the latest checkpoint:
    save_checkpoint(latest, model, optim, step, state.tokenizer_meta, state.best_val, cfg, state.git, rng_state)

    # Save the best checkpoint:
    if best_checkpoint:
        tmp = best.with_suffix('.tmp')
        shutil.copyfile(latest, tmp)            # latest checkpoint is the best checkpoint
        os.replace(tmp, best)                   # atomic: never leaves a half-written checkpoint


@torch.no_grad()
def estimate_loss(cfg: TrainConfig, model: nn.Module, train_data: TokenSplit, val_data: TokenSplit, ddp: DDPInfo):
    '''
    Function to estimate the smoothed loss over 'eval_iters'.

    Parameters
    ----------
    cfg: TrainConfig
        Configurations to use.
    model: nn.Module
        Model to compute the loss for.
    train_data: TokenSplit
        Train data.
    val_data: TokenSplit
        Validation data.
    ddp: DDPInfo
        Distributed data parallelism instance.

    Returns
    -------
    losses_smoothed: dict
        Loss value for train and validation data smoothed over 'eval_iters'.

    '''
    # Initialization:
    losses_smoothed = {}
    model.eval()
    iters = max( [1, cfg.eval_iters // ddp.world_size] )

    # Loop over train and validation data:
    for split, data in zip(['train', 'val'], [train_data, val_data]):
        losses = torch.zeros(iters, device=ddp.device)
        for k in range(iters):          # loop over smoothed iterations
            xb, yb = get_batch_rand(data, cfg, ddp.device)
            with autocast_ctx(cfg.device, cfg.precision):
                _, loss = model(xb, yb)
            losses[k] = loss
        loss_mean = losses.mean()
        if ddp.is_active:
            dist.all_reduce(loss_mean, op=dist.ReduceOp.SUM)
            loss_mean /= ddp.world_size
        losses_smoothed[split] = loss_mean
    model.train()

    return losses_smoothed


#%% Run records:

def write_run_report(cfg: TrainConfig, model: nn.Module, state: RunState):
    '''
    Function to save report.md for a completed run: the summary and the fixed-seed samples first, then the
    configuration and the environment. The summary is computed from results.csv, so resumed runs are summarized in full.

    Parameters
    ----------
    cfg: TrainConfig
        Configurations used.
    model: nn.Module
        Trained model, for the parameter count and the samples.
    state: RunState
        Logging tools and the tokenizer metadata.

    '''
    summary = table_section(summary_rows(cfg, model), SUMMARY_COLS, f'Summary: {cfg.run_dir.name}')
    samples = samples_section(cfg, model, state)
    write_report(cfg.run_dir / 'report.md', [summary, samples], config_record(cfg), load_json(cfg.run_dir / 'env.json'))


def summary_rows(cfg: TrainConfig, model: nn.Module) -> list[dict]:
    '''Function to compute the headline numbers of a run from its results.csv, as preformatted table rows.'''

    # Initialization:
    rows = load_rows_csv(cfg.run_dir / 'results.csv')
    best, last = min(rows, key=lambda r: r['val']), rows[-1]        # best and last values per column
    train_s = sum(r['train_s'] for r in rows)
    mean_tok_per_sec = _rows_mean('tok_per_sec', rows)              # tokens trained / seconds
    gpu_mem = max(r['gpu_mem'] for r in rows[1:]) if len(rows) >= 1 and not math.isnan(rows[0]['gpu_mem']) else None
    mean_mfu = _rows_mean('mfu', rows)
    hellaswag_acc = last['hellaswag_acc'] if not math.isnan(last['hellaswag_acc']) else None

    # Construct the dictionary containing the summary rows:
    summary = {
        'parameters': f'{get_param_count(model):,}',
        'steps': f"{last['step']:,}",
        'training time (s)': f'{train_s:,.0f}',
        'tokens': f"{last['tokens']:,}",
        'final train loss': f"{last['train']:.4f}",
        'final val loss': f"{last['val']:.4f}",
        'best val loss': f"{best['val']:.4f} (step {best['step']:,})",
    }
    if mean_tok_per_sec is not None: summary['mean throughput (tok/s)'] = f'{mean_tok_per_sec:,.0f}'
    if gpu_mem is not None: summary['peak GPU memory (GiB)'] = f'{gpu_mem:,.1f}'
    if mean_mfu is not None: summary['mean MFU (%)'] = f'{mean_mfu:,.1f}'
    if hellaswag_acc is not None: summary['HellaSwag accuracy'] = f'{hellaswag_acc:.4f}'

    return [dict(metric=k, value=v) for k, v in summary.items()]


def _rows_mean(col: str, rows: list[dict]) -> float | None:
    '''Function to compute the weighted mean of a column across the 'results.csv' rows excluding first step that might include one time costs.'''
    if len(rows) <= 1 or math.isnan(rows[0][col]): return None
    return sum(r[col] * r['train_s'] for r in rows[1:]) / sum(r['train_s'] for r in rows[1:])


def samples_section(cfg: TrainConfig, model: nn.Module, state: RunState, step: int | None = None) -> str:
    '''
    Function to generate one fixed-seed sample per prompt from the model, comparable across steps and runs.

    Parameters
    ----------
    cfg: TrainConfig
        Configurations used; 'sample_prompts', 'sample_tokens', and 'sample_seed' control the samples.
    model: nn.Module
        Trained model.
    state: RunState
        Logging tools and the tokenizer metadata.
    step: int, optional
        Current training step. None for final step.

    Returns
    -------
    section: str
        Markdown section with the samples, or a note that sampling failed; sampling must not fail a finished run.

    '''
    if step is None:
        header = (f'### Samples\n\nFinal model (step {cfg.max_iters}), seed {cfg.sample_seed}, '
                f'temperature {cfg.sample_temp}, topk {cfg.sample_topk}, {cfg.sample_tokens} new tokens.')
    else:
        header = f'\n\n### Step {step}'             # truncate_samples_md() depends on this pattern

    try:
        tok = build_tokenizer(state.tokenizer_meta)
        parts = [header]
        for prompt in cfg.sample_prompts:
            text = generate_text(model, tok, prompt, cfg.sample_tokens, cfg.sample_temp, cfg.sample_topk, use_cache=False, seed=cfg.sample_seed)
            parts.append(f'#### Prompt: {prompt!r}\n\n```text\n{text}\n```')
        return '\n\n'.join(parts)
    except Exception as err:
        state.logger.warning(f'Sampling failed: {err!r}')
        return f'{header}\n\nSampling failed: `{err!r}`'


def write_inference_ckpt(cfg: TrainConfig, state: RunState):
    '''
    Function to export best.pt as model.pt, an inference-only checkpoint, and check that it reproduces best.pt.
    A failed check raises, so a bad export stops the run on the training machine rather than surfacing later.

    Parameters
    ----------
    cfg: TrainConfig
        Configurations used.
    state: RunState
        Logging tools.

    '''
    if cfg.ckpt_freq == 0: return       # checkpointing is not requested
    src, dst = cfg.run_dir / 'best.pt', cfg.run_dir / 'model.pt'
    save_inference_checkpoint(src, dst)
    rel_err = check_inference_checkpoint(src, dst)
    state.logger.info(f'Saved {dst} ({dst.stat().st_size / 2**20:,.0f} MiB, '
                      f'logits relative error vs best.pt {rel_err:.1e})')
