import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused single-launch kernel:
#   softmax over dim 0 (rows, M), then count_nonzero over dim 1 (cols, N) per row.
# x[i,j]; colmax[j]=max_i x[i,j]; colsum[j]=sum_i exp(x[i,j]-colmax[j]);
#   s[i,j]=exp(x[i,j]-colmax[j])/colsum[j]; out[i]=sum_j (s[i,j]!=0)
# One program handles the full [M,N] tile (both dims small for this op).
@triton.jit
def _softmax_count_nonzero_kernel(X, Out,
                                  M, N,
                                  BM: tl.constexpr, BN: tl.constexpr):
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # x tile [BM, BN], x[i,j] at i*N + j
    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask2d, other=float('-inf'))

    # column reductions over rows (axis 0)
    col_max = tl.max(x, 0)            # [BN]
    e = tl.exp(x - col_max[None, :])
    e = tl.where(mask2d, e, 0.0)
    col_sum = tl.sum(e, 0)            # [BN]

    # softmax tile [BM, BN]
    s = e / col_sum[None, :]

    # count_nonzero over dim 1 (axis 1) per row
    nz = (s != 0.0).to(tl.int32)
    nz = tl.where(mask_n[None, :], nz, 0)
    cnt = tl.sum(nz, 1)               # [BM]
    tl.store(Out + offs_m, cnt.to(tl.int64), mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        dev = x.device
        x32 = x.float()

        out = torch.empty((M,), device=dev, dtype=torch.int64)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        _softmax_count_nonzero_kernel[(1,)](x32, out, M, N, BM=BM, BN=BN)

        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
