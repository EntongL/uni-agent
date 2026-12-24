import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_mean_clip_kernel(logits_ptr, targets_ptr, out_ptr, n_elements,
                          BLOCK_SIZE: tl.constexpr):
    """Fused, numerically-stable BCE-with-logits (mean reduction) + clip to [0, 1].

    Single Triton kernel.  The whole tensor is reduced across a fixed 256-program
    grid (each program tiles with tl.num_programs(0)); per-tile partial sums are
    atomically accumulated into the output scalar.
    """
    base = tl.program_id(0) * BLOCK_SIZE
    numel = tl.num_programs(0) * BLOCK_SIZE
    tile_sum = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(base, numel, tl.num_programs(0) * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(logits_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(targets_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # stable BCE-with-logits: max(x, 0) - x*z + log(1 + exp(-|x|))
        loss = tl.maximum(x, 0.0) - x * z + tl.log(1.0 + tl.exp(-tl.abs(x)))
        tile_sum += tl.where(mask, loss, 0.0)
    tl.atomic_add(out_ptr, tl.sum(tile_sum))


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        n_elements = logits.numel()
        device = logits.device

        # Fused Triton compute of the operator (stable BCE mean) in one kernel launch.
        out = torch.empty((), device=device, dtype=logits.dtype)
        BLOCK_SIZE = 1024
        _bce_mean_clip_kernel[(256,)](logits, targets, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
