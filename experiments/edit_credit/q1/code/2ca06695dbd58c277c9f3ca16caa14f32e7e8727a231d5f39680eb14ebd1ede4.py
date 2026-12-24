import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _act_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # y = hardswish(tanh(x)) computed in fp32
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    t = tl.math.tanh(x)
    relu6 = tl.maximum(tl.minimum(t + 3.0, 6.0), 0.0)
    y = t * relu6 / 6.0
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _gemv_kernel(A, B, C, bias, M, N, K,
                 BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                 BLOCK_SIZE_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_SIZE_K):
        offs_k = k + tl.arange(0, BLOCK_SIZE_K)
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None], other=0.0)
        b = tl.load(B + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :], other=0.0)
        acc += tl.sum(a[:, :, None] * b[None, :, :], 1)

    bias_val = tl.load(bias + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias_val[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        x32 = x.to(torch.float32)
        W = self.linear.weight
        b = self.linear.bias

        act = torch.empty_like(x32)
        numel = x32.numel()
        _act_kernel[(triton.cdiv(numel, 1024),)](x32, act, numel, BLOCK_SIZE=1024)

        out = torch.empty((M, N), dtype=torch.float32, device=x32.device)
        BM = 16
        BN = 64
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemv_kernel[grid](act, W, out, b, M, N, K,
                           BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=BK)

        return out.to(x.dtype)
