import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr, B, M, K, N,
                    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    offs_b = tl.arange(0, B)
    offs_i = tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BN)
    # x[b,i,k] broadcast to (B,M,K,1)
    xb = tl.load(x_ptr + offs_b[:, None, None, None] * (M * K)
                 + offs_i[None, :, None, None] * K
                 + offs_k[None, None, :, None])
    # y[b,k,j] broadcast to (B,1,K,N)
    yb = tl.load(y_ptr + offs_b[:, None, None, None] * (K * N)
                 + offs_k[None, None, :, None] * N
                 + offs_n[None, None, None, :])
    # sum over (b,i,k,j) of x[b,i,k]*y[b,k,j] == sum(bmm(x,y))
    acc = tl.sum(xb * yb)
    tl.store(out_ptr, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _bmm_sum_kernel[(1,)](x, y, out, B, M, K, N, BM=M, BK=K, BN=N)
        return out
