import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_round_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                         M, N, K,
                         BLOCK_M: tl.constexpr,
                         BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K):
        x = tl.load(x_ptr + offs_m * K + k, mask=mask_m, other=0.0)
        w = tl.load(w_ptr + offs_n * K + k, mask=mask_n, other=0.0)
        acc += x[:, None] * w[None, :]

    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    # torch.round == round half to even (banker's rounding)
    fl = tl.floor(acc)
    frac = acc - fl
    up = fl + 1.0
    d_lo = frac
    d_hi = 1.0 - frac
    cand = tl.where(d_lo < d_hi, fl, up)
    fl_even = (tl.floor(fl).to(tl.int64) % 2 == 0)
    up_even = (tl.floor(up).to(tl.int64) % 2 == 0)
    even_choice = tl.where(fl_even, fl, up)
    acc = tl.where(d_lo == d_hi, even_choice, cand)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        bias = self.bias
        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_round_kernel[grid](x, w, bias, out, M, N, K,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
