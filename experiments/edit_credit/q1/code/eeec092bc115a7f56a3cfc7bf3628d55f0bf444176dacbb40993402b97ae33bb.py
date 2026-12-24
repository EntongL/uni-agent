import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(
    x_ptr, out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    # Match the NPU reference: flatten(stack(meshgrid(x,x), dim=2)) -> 1D of size N*N*2.
    # NPU layout: [tanh(x[c]) for all c][tanh(x[r]) for all r] over the N*N grid.
    total = N * N
    for base in range(0, total * 2, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total * 2
        ch = idx // total          # 0 = col channel, 1 = row channel
        pos = idx % total          # position in the N*N grid
        r = pos // N
        c = pos % N
        val_r = tl.load(x_ptr + r, mask=mask, other=0.0)
        val_c = tl.load(x_ptr + c, mask=mask, other=0.0)
        val = tl.where(ch == 0, val_c, val_r)
        tl.store(out_ptr + idx, tl.math.tanh(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.tanh = nn.Tanh()
        self.in_features = in_features

    def forward(self, x):
        N = self.in_features
        out = torch.empty((N * N * 2,), device=x.device, dtype=x.dtype)
        BLOCK = 32
        grid = (256,)
        _meshgrid_stack_tanh_kernel[grid](x, out, N, BLOCK=BLOCK, num_warps=4)
        return out
