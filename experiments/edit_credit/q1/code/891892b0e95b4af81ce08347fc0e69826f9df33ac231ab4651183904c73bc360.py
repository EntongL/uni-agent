import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_linear_kernel(X, W, B, OUT, M,
                              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, N, K):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = X + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK
        w_ptrs += BK * N
    b = tl.load(B + rn)
    h = acc + b[None, :]
    sig = tl.sigmoid(h)
    h = h * sig
    h = tl.exp(h) - 1.0
    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, h.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        w = torch.empty(in_features, in_features)
        b = torch.empty(in_features)
        torch.nn.init.kaiming_uniform_(w, a=5 ** 0.5)
        bound = 1.0 / w.shape[1]
        torch.nn.init.uniform_(b, -bound, bound)
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(b)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.weight.shape[0]
        w = self.weight
        b = self.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = min(triton.next_power_of_2(M), 128)
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_expm1_linear_kernel[grid](x, w, b, out, M, BM=BM, BN=BN, BK=BK, N=N, K=K)
        return out
