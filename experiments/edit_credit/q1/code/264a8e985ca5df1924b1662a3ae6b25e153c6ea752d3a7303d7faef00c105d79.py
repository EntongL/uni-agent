import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_log_softmax_kernel(x_ptr, y_ptr, out_ptr, N, M, BLOCK_M: tl.constexpr):
    # x, y: [N, M]; out: [N]
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    x = tl.load(x_ptr + n * M + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + n * M + offs, mask=mask, other=0.0)
    dot = tl.sum(x * y)
    nx = tl.sqrt(tl.sum(x * x))
    ny = tl.sqrt(tl.sum(y * y))
    cos_sim = dot / (nx * ny)
    tl.store(out_ptr + n, cos_sim)


@triton.jit
def _log_softmax_kernel(in_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # in, out: [N]
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(in_ptr + offs, mask=mask, other=float('-inf'))
    max_val = tl.max(vals)
    exp = tl.exp(vals - max_val)
    sum_exp = tl.sum(exp)
    result = tl.log(exp / sum_exp)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.shape[0]
        M = x.numel() // N
        cos_sim = torch.empty(N, dtype=x.dtype, device=x.device)
        BLOCK_M = triton.next_power_of_2(M)
        _cosine_log_softmax_kernel[(N,)](x, y, cos_sim, N, M, BLOCK_M=BLOCK_M)
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _log_softmax_kernel[(1,)](cos_sim, out, N, BLOCK_N=BLOCK_N)
        return out
