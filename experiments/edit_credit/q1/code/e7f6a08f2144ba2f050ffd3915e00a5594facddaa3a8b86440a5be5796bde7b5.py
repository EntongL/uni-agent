import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_mean_kernel(
    logits_ptr,
    targets_ptr,
    acc_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Single program walks the whole (small) tensor and writes the clipped mean.
    total = 0.0
    for off in range(0, N, BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(logits_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(targets_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        # Numerically stable BCE-with-logits elementwise loss (matches torch):
        #   loss = max(x, 0) - x * t + log(1 + exp(-|x|))
        ax = tl.abs(x)
        log_term = tl.log(1.0 + tl.exp(-ax))
        loss = tl.maximum(x, 0.0) - x * t + log_term
        total += tl.sum(loss)

    mean = total / N
    clipped = tl.minimum(tl.maximum(mean, 0.0), 1.0)
    tl.store(acc_ptr, clipped)


@triton.jit
def _read_scalar(src_ptr, dst_ptr):
    v = tl.load(src_ptr)
    tl.store(dst_ptr, v)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        device = logits.device
        N = logits.numel()

        acc = torch.empty(1, device=device, dtype=torch.float32)
        out = torch.empty((), device=device, dtype=torch.float32)

        BLOCK_SIZE = 256
        _bce_mean_kernel[(1,)](logits, targets, acc, N, BLOCK_SIZE=BLOCK_SIZE)

        # Materialize the 0-dim scalar result by copying the accumulator's value
        # into out's storage in-kernel (avoids extra elementwise aten launches).
        _read_scalar[(1,)](acc, out)
        return out


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
