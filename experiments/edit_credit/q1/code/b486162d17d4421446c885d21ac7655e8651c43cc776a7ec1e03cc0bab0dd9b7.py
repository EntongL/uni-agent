import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_cnt_nonzero_kernel(X, Y, OUT,
                            M, K, N,
                            BK: tl.constexpr, BN: tl.constexpr):
    # one program per (m, b); compute row m of x_b @ y_b and count nonzero over N
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BN)
    mask_k = offs_k < K
    base_x = X + pid_b * M * K
    base_y = Y + pid_b * K * N
    x = tl.load(base_x + pid_m * K + offs_k, mask=mask_k, other=0.0)  # [BK]
    cnt = tl.zeros((), dtype=tl.int32)
    for n in range(0, N, BN):
        offs_nn = n + offs_n
        mask_n = offs_nn < N
        ym = mask_k[:, None] & mask_n[None, :]
        y = tl.load(base_y + offs_k[:, None] * N + offs_nn[None, :], mask=ym, other=0.0)  # [BK, BN]
        prod = tl.sum(x[:, None] * y, axis=0)  # [BN]
        nz = (prod != 0) & mask_n
        cnt += tl.sum(nz.to(tl.int32))
    tl.store(OUT + pid_b * M + pid_m, cnt.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        BK = triton.next_power_of_2(K)
        BN = triton.next_power_of_2(N)
        out = torch.empty((B, M), device=x.device, dtype=torch.int64)
        _bmm_cnt_nonzero_kernel[(M, B)](x, y, out, M, K, N, BK, BN)
        return out
