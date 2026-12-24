import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_exp_kernel(X, W, OUT, N, L, BLOCK_L: tl.constexpr):
    # X/OUT are contiguous (N, L). L = M*K (all non-channel dims folded).
    # element (n, l): out = exp(x) * (x>=0 ? 1 : W[n])
    pid_n = tl.program_id(0)
    pid_l = tl.program_id(1)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask = offs_l < L
    base = pid_n * L + offs_l
    xv = tl.load(X + base, mask=mask)
    ev = tl.exp(xv)
    wv = tl.load(W + pid_n)
    sel = tl.where(ev >= 0, 1.0, wv)
    res = ev * sel
    tl.store(OUT + base, res, mask=mask)


def _prelu_exp_forward(x, weight):
    # x: (M, N, K) contiguous, channel axis = 1 (N).
    M, N, K = x.shape
    L = M * K
    xn = x.permute(1, 0, 2).reshape(N, L).contiguous()
    out = torch.empty_like(xn)
    BLOCK_L = 256
    grid = (N, triton.cdiv(L, BLOCK_L))
    _prelu_exp_kernel[grid](xn, weight, out, N, L, BLOCK_L=BLOCK_L)
    return out.reshape(N, M, K).permute(1, 0, 2)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.weight = nn.Parameter(torch.full((in_features,), 0.25))

    def forward(self, x):
        orig_shape = x.shape
        N = self.in_features
        M = orig_shape[0]
        K = x.numel() // (M * N)
        x3 = x.reshape(M, N, K)
        out3 = _prelu_exp_forward(x3, self.weight)
        return out3.reshape(orig_shape)
