import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowmax_kernel(x_ptr, out_ptr, M, BLOCK: tl.constexpr):
    # x is (R, M) row-major; out[r] = max_j x[r, j].
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + r * M + c, mask=c < M, other=float('-inf'))
    tl.store(out_ptr + r, tl.max(v))


@triton.jit
def _transpose_kernel(a_ptr, o_ptr, rows, cols, BLOCK: tl.constexpr):
    # a is (rows, cols); o[c, r] = a[r, c].
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    v = tl.load(a_ptr + r * cols + c, mask=c < cols, other=0.0)
    tl.store(o_ptr + c * rows + r, v, mask=c < cols)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # Operator (faithful canonical): x = max(x, dim=dim); out = einsum("ijk->kj", x).
        # out[j, k] = max_i x[i, j, k].
        x = x.contiguous()
        N, H, W = x.shape
        if self.dim == 0:
            row = x.view(N, H * W).contiguous()
            m = torch.empty((H * W,), dtype=x.dtype, device=x.device)
            _rowmax_kernel[(H * W,)](row, m, N, BLOCK=16)
            res = torch.empty((W, H), dtype=x.dtype, device=x.device)
            _transpose_kernel[(H * W,)](m, res, H, W, BLOCK=128)
        elif self.dim == 1:
            row = x.view(N * H, W).contiguous()
            m = torch.empty((N * W,), dtype=x.dtype, device=x.device)
            _rowmax_kernel[(N * W,)](row, m, H, BLOCK=128)
            res = torch.empty((W, N), dtype=x.dtype, device=x.device)
            _transpose_kernel[(N * W,)](m, res, N, W, BLOCK=128)
        else:
            row = x.view(N * H, W).contiguous()
            m = torch.empty((N * H,), dtype=x.dtype, device=x.device)
            _rowmax_kernel[(N * H,)](row, m, W, BLOCK=128)
            res = torch.empty((W, N * H), dtype=x.dtype, device=x.device)
            _transpose_kernel[(N * H,)](m, res, N * H, W, BLOCK=128)
        return res
