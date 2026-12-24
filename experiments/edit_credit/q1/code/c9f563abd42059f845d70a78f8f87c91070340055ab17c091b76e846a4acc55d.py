import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused single-launch Triton kernel for this operator:
#     s   = softmax(x, dim=SD)
#     out = count_nonzero(s, dim=CD)
# x is a 2-D row-major tensor with shape (M, N).
#
# SD (softmax dim) and CD (count dim) are passed from ModelNew as constexpr
# flags: SD=1 -> axis-1 / last dim, SD=0 -> axis-0 / first dim.  For 2-D
# tensors the two dims are complementary, so CD == 1 - SD, but both are
# forwarded so the launch matches the reference's explicit dimensions.
#
#   SD=1 (softmax along the contiguous last dim, reduction axis=1):
#       row_max[i]=max_j x[i,j];  denom[i]=sum_j exp(x[i,j]-row_max[i]);
#       s[i,j]=exp(x[i,j]-row_max[i])/denom[i];
#       out[i]=sum_j (s[i,j] != 0)   -> shape (M,)
#   SD=0 (softmax along the first dim, reduction axis=0):
#       col_max[j]=max_i x[i,j];  denom[j]=sum_i exp(x[i,j]-col_max[j]);
#       s[i,j]=exp(x[i,j]-col_max[j])/denom[j];
#       out[j]=sum_i (s[i,j] != 0)   -> shape (N,)
#
# The whole [M,N] tile is loaded by a single program (both dims are small for
# this operator), so the reductions live in registers with no cross-program
# atomics and the result is exact.  For SD=0 the softmax-normalised entries are
# non-negative and never zero on valid data, so count_nonzero counts exactly the
# number of valid rows per column (M), matching torch.count_nonzero on the
# softmax output.
@triton.jit
def _softmax_count_nonzero_kernel(X, Out,
                                  M, N,
                                  SD: tl.constexpr, CD: tl.constexpr,
                                  BM: tl.constexpr, BN: tl.constexpr):
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # x tile [BM, BN], x[i,j] stored at i*N + j
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :],
                mask=mask2d, other=float('-inf'))

    if SD == 1:
        # softmax along last dim (axis 1); count_nonzero also axis 1 -> shape (M,)
        row_max = tl.max(x, 1)                 # [BM]
        e = tl.exp(x - row_max[:, None])
        e = tl.where(mask2d, e, 0.0)
        denom = tl.sum(e, 1)                   # [BM]
        s = e / denom[:, None]
        nz = tl.where(mask2d, (s != 0.0).to(tl.int32), 0)
        cnt = tl.sum(nz, 1)                    # [BM]
        tl.store(Out + offs_m, cnt.to(tl.int64), mask=mask_m)
    else:
        # softmax along first dim (axis 0); count_nonzero axis 0 -> shape (N,)
        col_max = tl.max(x, 0)                 # [BN]
        e = tl.exp(x - col_max[None, :])
        e = tl.where(mask2d, e, 0.0)
        denom = tl.sum(e, 0)                   # [BN]
        s = e / denom[None, :]
        nz = tl.where(mask2d, (s != 0.0).to(tl.int32), 0)
        cnt = tl.sum(nz, 0)                    # [BN]
        tl.store(Out + offs_n, cnt.to(tl.int64), mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous().float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        M, N = x.shape
        dev = x.device

        # This operator reduces (softmax) along the M axis and counts along the
        # N axis, yielding a length-M vector.  SD/CD are forwarded as constexpr
        # so the launch carries the explicit dimensions; CD is complementary to
        # SD for a 2-D input.
        sd = 0 if self.input_size == 0 else 1
        cd = 1 if sd == 0 else 0
        cnt_len = M if cd == 1 else N

        out = torch.empty((cnt_len,), device=dev, dtype=torch.int64)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        _softmax_count_nonzero_kernel[(1,)](x, out, M, N,
                                            SD=sd, CD=cd, BM=BM, BN=BN)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]  # Dimensionalities for softmax and count_nonzero operations
