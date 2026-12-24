import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_logical_not_kernel(P, T, OUT, numel, NUM_CTA, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    p = tl.load(P + offs, mask=mask, other=0.0)
    t = tl.load(T + offs, mask=mask, other=0.0)
    d = p - t
    tl.store(OUT + 2 * pid, tl.sum(d * d, axis=0))
    total = tl.atomic_add(OUT + 1, 1.0)
    if tl.cast(total == NUM_CTA, tl.int1):
        tl.atomic_xchg(OUT + 1, 0.0)
        total_sum = tl.load(OUT + 2)
        loss = total_sum / numel
        result = (loss == 0.0).to(tl.float32)
        tl.store(OUT + 3, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        numel = predictions.numel()
        BLOCK_SIZE = 1024
        NUM_CTA = 256
        device = predictions.device
        out = torch.empty(3 + 2 * NUM_CTA, device=device, dtype=torch.float32)
        out.zero_()
        _mse_logical_not_kernel[(NUM_CTA,)](predictions, targets, out, numel, NUM_CTA, BLOCK_SIZE=BLOCK_SIZE)
        result = out[3]
        return result
