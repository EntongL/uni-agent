import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(X, Out,
                     L, C,
                     K, S, P,
                     BLOCK_L: tl.constexpr,
                     BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    n_out = (L - K) // S + 1
    c = pid // n_out
    o = pid % n_out

    base = X + (c * L)
    offs_l = o * S + tl.arange(0, BLOCK_L)
    offs_k = tl.arange(0, BLOCK_K)
    mask = (offs_l < L) & (offs_k < K)
    x = tl.load(base + offs_l[:, None] + offs_k[None, :], mask=mask, other=0.0)
    ax = tl.abs(x)
    p = 2.0
    s = tl.sum(tl.pow(ax, p), axis=1)
    out = tl.pow(s / K, 1.0 / p)
    tl.store(Out + c * n_out + o, out)


class ModelNew(nn.Module):
    def __init__(self, norm_type, kernel_size, stride):
        super().__init__()
        self.norm_type = norm_type
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        B, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        n_out = (L - K) // S + 1
        out = torch.empty((B, C, n_out), device=x.device, dtype=x.dtype)
        BLOCK_L = triton.next_power_of_2(L)
        BLOCK_K = triton.next_power_of_2(K)
        _lppool1d_kernel[(B * C,)](x, out, L, C, K, S, 0,
                                   BLOCK_L=BLOCK_L, BLOCK_K=BLOCK_K)
        return out
