import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_row(X, S, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=-float('inf'))
    x = x - tl.max(x, 0)
    e = tl.exp(x)
    s = e / tl.sum(e, 0)
    s = tl.maximum(s, 0.0)
    tl.store(S + row * N + offs, s, mask=mask)


@triton.jit
def _matmul_kernel(S, W, Bias, Out,
                    M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M
    rn = pid_n * BLOCK_N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(S + (rm + tl.arange(0, BLOCK_M)) * K + (k + tl.arange(0, BLOCK_K)),
                    mask=(rm + tl.arange(0, BLOCK_M)) < M, other=0.0)
        b = tl.load(W + (k + tl.arange(0, BLOCK_K)) * N + (rn + tl.arange(0, BLOCK_N)))
        acc += tl.dot(a, b)
    bias = tl.load(Bias + rn + tl.arange(0, BLOCK_N))
    omask = ((rm + tl.arange(0, BLOCK_M)) < M) & ((rn + tl.arange(0, BLOCK_N)) < N)
    tl.store(Out + (rm + tl.arange(0, BLOCK_M)) * N + (rn + tl.arange(0, BLOCK_N)),
             acc + bias[None, :], mask=omask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        num_classes = self.fc.out_features
        in_features = self.fc.in_features
        x_rowmajor = x.contiguous()
        weight_t = self.fc.weight.t().contiguous()  # [in_features, num_classes]
        bias = self.fc.bias.contiguous()
        s = torch.empty_like(x_rowmajor)
        _softmax_clamp_row[(x_rowmajor.shape[0],)](x_rowmajor, s, in_features, BLOCK_N=triton.next_power_of_2(in_features))
        out = torch.empty(x_rowmajor.shape[0], num_classes, device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid = ((x_rowmajor.shape[0] + BLOCK_M - 1) // BLOCK_M, (num_classes + BLOCK_N - 1) // BLOCK_N)
        _matmul_kernel[grid](s, weight_t, bias, out, x_rowmajor.shape[0], num_classes, in_features,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
