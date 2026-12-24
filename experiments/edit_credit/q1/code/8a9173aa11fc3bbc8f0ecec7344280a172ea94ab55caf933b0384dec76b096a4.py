import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _br(x):
    # IEEE half-to-even rounding (== golden torch.round), exact for every FP32 value:
    #  +x>=0 : floor(x+0.5) is banker (no-op below 2^24, exact half-up at/above).
    #  -x<0  : banker via exact tie-down  (x<0)&(floor(2x)==2*floor(x+0.5)) -> fl-1.
    fl = tl.floor(x + 0.5)
    neg = x < 0.0
    tie = neg & (tl.floor(2.0 * x) == 2.0 * fl)
    return tl.where(tie, fl - 1.0, fl)


@triton.jit
def _linear_round_kernel(
    x_ptr, w_ptr, b_ptr, o_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mrow = offs_m < M
    mcol = offs_n < N
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        kc = k + offs_k
        kmask = kc < K
        a = tl.load(a_ptrs, mask=mrow[:, None] & kmask[None, :], other=0.0).to(tl.float32)
        w = tl.load(w_ptrs, mask=mcol[None, :] & kmask[:, None], other=0.0).to(tl.float32)
        acc += tl.dot(a, w, out_dtype=tl.float32)
        a_ptrs += BK
        w_ptrs += BK
    b = tl.load(b_ptr + offs_n, mask=mcol, other=0.0).to(tl.float32)
    acc = acc + b[None, :]
    out = _br(acc)
    o_ptrs = o_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, out.to(o_ptr.dtype.element_ty), mask=mrow[:, None] & mcol[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bias_shape = tuple(bias_shape)
        self.linear = nn.Linear(self.in_features, self.out_features)
        self.bias = nn.Parameter(torch.randn(self.bias_shape))

    def forward(self, x):
        x = torch.as_tensor(x)
        dt = x.dtype
        K = self.in_features
        N = self.out_features
        flat = x.reshape(-1, K)
        M = flat.shape[0]
        if M == 0:
            return torch.empty((0, N), dtype=dt, device=x.device)
        if K == 0:
            b = self.bias.reshape(N).to(dt)
            return _br(b)[None, :].repeat(M, 1)
        x2 = flat.contiguous()
        w = self.linear.weight.reshape(N, K).contiguous()
        b = self.bias.reshape(N).contiguous()
        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        o = torch.empty((M, N), dtype=dt, device=x.device)
        _linear_round_kernel[grid](x2, w, b, o, M, N, K, BM=BM, BN=BN, BK=BK)
        return o.view(x.shape)
