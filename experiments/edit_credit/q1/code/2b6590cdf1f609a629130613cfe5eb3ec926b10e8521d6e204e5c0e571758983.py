import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_count_nonzero_kernel(x_ptr, y_ptr, out_ptr,
                              B, M, N, K, dim,
                              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (M * N)
    rem = pid % (M * N)
    i = rem // N
    j = rem % N

    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BN)
    nmask = offs_n < BN

    x_row = x_ptr + (b * M * K) + i * K
    y_col = y_ptr + (b * K * N) + j

    # (BK,) x (BK,BN) -> (BK,BN)
    xk = tl.load(x_row + offs_k, mask=(offs_k < K), other=0.0)
    acc = tl.zeros((BK, BN), dtype=xk.dtype)
    for kk in tl.range(0, K, BK):
        yb = tl.load(y_col + (kk + offs_k)[:, None] * N + offs_n[None, :],
                     mask=((kk + offs_k)[:, None] < K) & nmask[None, :], other=0.0)
        acc += xk[:, None] * yb

    # reduce over k (axis 0): (BN,)
    nz = tl.sum((acc != 0.0).to(tl.int32), axis=0)
    cnt = tl.sum(nz)

    if dim == 0:
        out_idx = (b * N + j)
    else:
        out_idx = (b * M + i) * N + j
    tl.store(out_ptr + out_idx, cnt)


def _cdiv(a, b):
    return (a + b - 1) // b


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        dev = x.device
        out = torch.empty((B, M, N), device=dev, dtype=torch.int64)
        if M <= 0 or N <= 0 or K <= 0:
            return out
        BM = max(1, min(16, triton.next_power_of_2(M)))
        BN = max(1, min(16, triton.next_power_of_2(N)))
        BK = max(1, min(16, triton.next_power_of_2(K)))
        grid = (B * M * N,)
        _bmm_count_nonzero_kernel[grid](x, y, out, B, M, N, K, self.dim, BM=BM, BN=BN, BK=BK)
        return out.reshape(B, M, N)
