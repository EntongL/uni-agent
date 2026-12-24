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
    # out shape: (N*N, N). row r in [0, N*N), col k in [0, N).
    # row-major flatten of (N,N) meshgrid: r = a*N + b, a in [0,N), b in [0,N)
    # stacked 2-channel [x[a], x[b]] reshaped to N cols -> col k channel = k % 2
    for row0 in range(0, N * N, BLOCK):
        rows = row0 + tl.arange(0, BLOCK)
        row_mask = rows < N * N
        a = rows // N
        b = rows % N
        val_r = tl.load(x_ptr + a, mask=row_mask, other=0.0)
        val_c = tl.load(x_ptr + b, mask=row_mask, other=0.0)
        for k in range(0, N):
            if k % 2 == 0:
                val = val_r
            else:
                val = val_c
            tl.store(out_ptr + rows * N + k, tl.math.tanh(val), mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.tanh = nn.Tanh()
        self.in_features = in_features

    def forward(self, x):
        N = self.in_features
        out = torch.empty((N * N, N), device=x.device, dtype=x.dtype)
        BLOCK = 32
        grid = (256,)
        _meshgrid_stack_tanh_kernel[grid](x, out, N, BLOCK=BLOCK, num_warps=4)
        return out
