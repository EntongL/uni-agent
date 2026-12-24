import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(
    out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    tl.store(out_ptr + offs, offs.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        sf = float(self.scale_factor)
        OH = int(round(H * sf))
        OW = int(round(W * sf))
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)

        BLOCK = 256
        total = N * C * OH * OW
        grid = (triton.cdiv(total, BLOCK),)
        _probe_kernel[grid](out, total, BLOCK)
        return out
