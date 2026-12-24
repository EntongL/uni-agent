import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, Y, HALF, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        gate = tl.load(X + idx * 2, mask=mask)
        lin = tl.load(X + idx * 2 + 1, mask=mask)
        out = gate * tl.sigmoid(gate) * lin
        tl.store(Y + idx * HALF, out, mask=mask)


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
        # GLU along dim: output shape replaces s[dim] with half
        out_shape = list(s)
        out_shape[dim] = half
        y1 = torch.empty(out_shape, dtype=x1.dtype, device=x1.device)
        y2 = torch.empty(out_shape, dtype=x2.dtype, device=x2.device)
        n = y1.numel()
        block = 1024
        grid = (256,)
        _glu_kernel[grid](x1, y1, half, n, BLOCK=block)
        _glu_kernel[grid](x2, y2, half, n, BLOCK=block)
        return torch.cat((y1, y2), dim=dim)
