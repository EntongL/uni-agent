import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(
    A, B, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


@triton.jit
def _fused_kernel(
    C, Out,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_n_full = tl.arange(0, N)

    # per-row logsumexp over the full row (dim=1)
    row_tile = tl.load(C + offs_m[:, None] * N + offs_n_full[None, :])
    rt_max = tl.max(row_tile, 1)
    rt_exp = tl.exp(row_tile - rt_max[:, None])
    rt_lse = rt_max + tl.log(tl.sum(rt_exp, 1))

    # tile of log_softmax values
    tile = tl.load(C + offs_m[:, None] * N + offs_n[None, :])
    logsm = tile - rt_lse[:, None]
    sig = tl.sigmoid(logsm)
    hs = sig * 0.2 + 0.5
    hs = tl.minimum(tl.maximum(hs, 0.0), 1.0)

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, hs)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size

        w = self.fc1.weight
        b = self.fc1.bias

        C = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](x, w, C, M, N, K, BM=BM, BN=BN, BK=BK)
        C = C + b

        Out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        FBM = 16
        FBN = 64
        fgrid = (triton.cdiv(M, FBM), triton.cdiv(N, FBN))
        _fused_kernel[fgrid](C, Out, M, N, BM=FBM, BN=FBN)
        return Out
