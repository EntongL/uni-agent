import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(X, W, B, Y,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs).to(tl.float32)
        b = tl.load(w_ptrs).to(tl.float32)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BK
        w_ptrs += BK * K

    bvec = tl.load(B + offs_n).to(tl.float32)
    acc += bvec[None, :]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty))


@triton.jit
def _act_kernel(Y, OUT,
                M, N,
                BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    y = tl.load(y_ptrs).to(tl.float32)

    # log_softmax over dim=1 (N)
    row_max = tl.max(y, axis=1)
    y_shifted = y - row_max[:, None]
    exp = tl.exp(y_shifted)
    sum_exp = tl.sum(exp, axis=1)
    log_softmax = y_shifted - tl.log(sum_exp)[:, None]

    # sigmoid
    sig = 1.0 / (1.0 + tl.exp(-log_softmax))

    # hardsigmoid: clamp(0.2*x + 0.5, 0, 1)
    hs = sig * 0.2 + 0.5
    hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, hs.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.hidden_size

        W = self.fc1.weight
        B = self.fc1.bias

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 32, 32, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](x, W, B, y, M, N, K, BM=BM, BN=BN, BK=BK)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        ABM, ABN = 64, 64
        grid2 = (triton.cdiv(M, ABM), triton.cdiv(N, ABN))
        _act_kernel[grid2](y, out, M, N, BM=ABM, BN=ABN)
        return [out]
