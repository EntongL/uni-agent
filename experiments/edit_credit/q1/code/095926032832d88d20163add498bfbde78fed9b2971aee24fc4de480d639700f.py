import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, W, K, T: tl.constexpr):
    pid = tl.program_id(0)
    k0 = pid % T
    i0 = (pid // T) * K
    offs = tl.arange(0, T)
    i = i0 + offs // K
    kk = k0 + offs % K
    base = x_ptr + i * W + kk
    c0 = tl.load(base)
    c1 = tl.load(base + W)
    c2 = tl.load(base + 2 * W)
    prod = (c0 * c1) * c2
    o = tl.load(other_ptr + (kk % W))
    pf = tl.floor(prod)
    of = tl.floor(o)
    pfr = prod - pf
    ofr = o - of
    pf64 = (pf + 0.5) - 0.5
    of64 = (of + 0.5) - 0.5
    r = ((pf64 - of64) + 2.0 * pf) * ofr
    tl.store(out_ptr + i * W + kk, r)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))
        self.H = input_shape[2]
        self.W = input_shape[3]

    def forward(self, x):
        C = x.shape[1]
        H = self.H
        W = self.W
        N = x.shape[0] * H * W
        out = torch.empty((N, 1, H, W), device=x.device, dtype=torch.float64)
        T = 32
        K = W // T
        IG = N // W
        _prod_xor_kernel[(IG * K,)](x, self.other, out, W, K, T=T)
        return out
