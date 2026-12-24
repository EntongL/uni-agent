import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rep_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # out linear index p (row-major over 2M x N).
    # row r = p // N, col c = p % N. source row = r // 2.
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = p // N
    col = p - row * N
    srow = row // 2

    src_idx = srow * N + col
    tl.store(out_ptr + p, tl.maximum(tl.load(x_ptr + src_idx), 0.0))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((2 * M, N), device=x.device, dtype=x.dtype)

        BLOCK = 128
        total = 2 * M * N
        grid = (triton.cdiv(total, BLOCK),)
        _relu_rep_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
