import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs * N + offs, mask=mask)
    y = tl.sigmoid(x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        out = torch.empty(N, device=x.device, dtype=x.dtype)
        BLOCK = 16
        grid = (triton.cdiv(N, BLOCK),)
        _sigmoid_diag_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
