import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(
    x_ptr, out_ptr,
    N, H, W,
    BLOCK: tl.constexpr,
):
    # x shape: (N, H, W). out[k, i] = max_j x[i, j, k].
    i = tl.program_id(0)
    k = tl.program_id(1)
    jw = tl.arange(0, BLOCK)
    mask = jw < H
    v = tl.load(x_ptr + i * H * W + jw * W + k, mask=mask, other=float('-inf'))
    m = tl.max(v)
    tl.store(out_ptr + k * N + i, m)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = torch.max(x, dim=self.dim)[0].contiguous()
        N, H, W = x.shape
        out = torch.empty((W, H), dtype=x.dtype, device=x.device)
        grid = (N, W)
        _max_einsum_kernel[grid](x, out, N, H, W, BLOCK=128)
        return out
