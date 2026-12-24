import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_any_gt_kernel(X, OUT, divisor, tolerance, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask, other=0.0)
    r = tl.fmod(x, divisor)
    cmp_bit = (r > tolerance).to(tl.int32)
    # zero-out masked lanes so they never trigger the reduction
    cmp_bit = tl.where(mask, cmp_bit, 0)
    blk_any = tl.max(cmp_bit)
    # logical OR across all programs (idempotent) into a single int slot
    tl.atomic_max(OUT, blk_any)


class ModelNew(nn.Module):
    def __init__(self, divisor, tolerance):
        super().__init__()
        self.divisor = divisor
        self.tolerance = tolerance

    def forward(self, x):
        xc = x.contiguous()
        n_elements = xc.numel()
        out_int = torch.zeros((), dtype=torch.int32, device=xc.device)
        if n_elements > 0:
            BLOCK_SIZE = 128
            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
            _fmod_any_gt_kernel[grid](xc, out_int, self.divisor, self.tolerance,
                                      n_elements, BLOCK_SIZE=BLOCK_SIZE)
        # 0-dim bool tensor matching torch.any(...)
        return (out_int > 0).to(torch.bool)
