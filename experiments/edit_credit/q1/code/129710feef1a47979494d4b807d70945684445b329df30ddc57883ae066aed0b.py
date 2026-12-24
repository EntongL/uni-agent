import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                         M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        # w is [N, K]; load [BN, BK] then transpose to [BK, BN]
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(x, tl.trans(w))

    b = tl.load(b_ptr + offs_n)
    result = acc + b[None, :]
    result = tl.math.tanh(result)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=m_mask[:, None])


@triton.jit
def _sort_rows_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=float('inf'))
    # iterative selection sort: find min, place it
    # Use a simple approach: repeated argmin over the vector
    # For N=512, do 512 iterations of finding min - too slow.
    # Instead use a bitonic-style or just rely on small N.
    # Use tl.sort if available, else manual.
    sorted_vals = tl.sort(vals)
    tl.store(out_ptr + row * N + offs, sorted_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM, BN, BK = 32, 64, 64
        grid = ((M // BM) * (N // BN),)
        _linear_tanh_kernel[(grid,)](x, w, b, out, M, N, K,
                                     BM=BM, BN=BN, BK=BK)

        sorted_out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BLOCK = 512
        _sort_rows_kernel[(M,)](out, sorted_out, M, N, BLOCK=BLOCK)

        return sorted_out
