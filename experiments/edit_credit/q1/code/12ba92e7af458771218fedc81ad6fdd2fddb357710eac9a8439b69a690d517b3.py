import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, Y, HALF, N, MAX_BLOCKS: tl.constexpr, BLOCK: tl.constexpr):
    # x is (..., 2*half, ...) with the GLU dim split into two contiguous halves:
    #   gate = x[..., :half, ...]  -> contiguous [0, HALF)
    #   lin  = x[..., half:, ...]  -> contiguous [HALF, 2*HALF)
    # out = gate * sigmoid(gate) * lin, written contiguously to y (N = HALF elems)
    pid = tl.program_id(0)
    nblocks = (N + BLOCK - 1) // BLOCK
    for b in range(pid, nblocks, MAX_BLOCKS):
        idx = b * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        gate = tl.load(X + idx, mask=mask)
        lin = tl.load(X + HALF + idx, mask=mask)
        out = gate * tl.sigmoid(gate) * lin
        tl.store(Y + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        dim = self.dim
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        s = x1.shape
        half = s[dim] // 2
        out_shape = list(s)
        out_shape[dim] = half
        y1 = torch.empty(out_shape, dtype=x1.dtype, device=x1.device)
        y2 = torch.empty(out_shape, dtype=x2.dtype, device=x2.device)
        n = y1.numel()
        grid = (256,)
        _glu_kernel[grid](x1, y1, half, n, MAX_BLOCKS=256, BLOCK=1024)
        _glu_kernel[grid](x2, y2, half, n, MAX_BLOCKS=256, BLOCK=1024)
        return torch.cat((y1, y2), dim=dim)
