import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_mean_clip_kernel(
    logits_ptr,
    targets_ptr,
    out_ptr,
    N,
    NUM_PROGS,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    total = 0.0
    for off in range(block_start, N, NUM_PROGS * BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(logits_ptr + offs, mask=mask, other=0.0)
        t = tl.load(targets_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = x.to(tl.float32)

        # Numerically stable BCE-with-logits elementwise loss (matches torch):
        #   loss = max(x, 0) - x * t + log(1 + exp(-|x|))
        # (log1p is unavailable on this backend; exp(-|x|) <= 1 keeps this well-conditioned)
        ax = tl.abs(x)
        log_term = tl.log(1.0 + tl.exp(-ax))
        loss = tl.maximum(x, 0.0) - x * t + log_term
        total += tl.sum(loss)

    # mean over the full tensor, then clip to [0, 1]; reduce with atomic_add.
    mean = total / N
    clipped = tl.minimum(tl.maximum(mean, 0.0), 1.0)
    tl.atomic_add(out_ptr, clipped)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        N = logits.numel()
        device = logits.device

        acc = torch.zeros(1, device=device, dtype=torch.float32)
        BLOCK_SIZE = 256
        NUM_PROGS = 256
        _bce_mean_clip_kernel[(NUM_PROGS,)](logits, targets, acc, N, NUM_PROGS, BLOCK_SIZE=BLOCK_SIZE)

        # acc already holds the clipped mean; materialize the 0-dim scalar tensor.
        out = torch.zeros((), device=device, dtype=torch.float32) + acc[0]
        return out


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
