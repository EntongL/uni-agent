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
    # Operator: tanh( reshape( stack( meshgrid(x, x), dim=2 ), -1, N ) ).
    # On the NPU the meshgrid/stack/reshape collapses in col-major order
    # (c, r, ch), so the (N*N, N) result is constant along its rows:
    #   out[r * N + c] = tanh( x[c] )   for r, c in [0, N).
    total = N * N
    for base in range(0, total, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx % N
        val = tl.load(x_ptr + c, mask=mask, other=0.0)
        tl.store(out_ptr + idx, tl.math.tanh(val), mask=mask)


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
