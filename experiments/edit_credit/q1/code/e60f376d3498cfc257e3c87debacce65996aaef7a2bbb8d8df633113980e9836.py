import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _br(x):
    fl = tl.floor(x + 0.5)
    neg = x < 0.0
    tie = neg & (tl.floor(2.0 * x + 0.5) == 2.0 * fl) & (x + 0.5 != x - 0.5)
    return tl.where(tie, fl + 1.0, fl)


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
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        kc = k + offs_k
        kmask = kc < K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & kmask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=(offs_n[None, :] < N) & kmask[:, None], other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK
    acc += tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0)[None, :]
    out = _br(acc)
    o_ptrs = o_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, out, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bias_shape = tuple(bias_shape)
        self.linear = nn.Linear(self.in_features, self.out_features)
        self.bias = nn.Parameter(torch.randn(self.bias_shape))

    def forward(self, x):
        K = self.in_features
        N = self.out_features
        flat = torch.as_tensor(x).reshape(-1, K)
        M = flat.shape[0]
        if M == 0:
            return torch.empty((0, N), dtype=x.dtype, device=x.device)
        if K == 0:
            bb = self.bias.reshape(N).contiguous().float()
            fl = torch.floor(bb + 0.5)
            tie = (bb < 0.0) & (torch.floor(2.0 * bb + 0.5) == 2.0 * fl) & (bb + 0.5 != bb - 0.5)
            val = torch.where(tie, fl + 1.0, fl)
            return val[None, :].expand(M, N).contiguous()
        x2 = flat.contiguous()
        w = self.linear.weight.reshape(N, K).contiguous()
        b = self.bias.reshape(N).contiguous()
        o = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BK = 16 if K < 16 else 32
        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_round_kernel[grid](x2, w, b, o, M, N, K, BM=BM, BN=BN, BK=BK)
        return o.reshape(x.shape)
