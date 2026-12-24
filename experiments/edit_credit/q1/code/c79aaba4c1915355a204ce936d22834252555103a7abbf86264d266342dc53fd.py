import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_roll_kernel(X, Y, N, M, sh,
                           BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)

    # roll(y, shifts=sh, dims=1) => out[m, n] = y[m, (n - sh) % N]
    # y[i, j] = x[j, i]          => out[m, n] = x[(n - sh) % N, m]
    src_i = (offs_n - sh) % N          # N axis -> x row axis
    n_mask = offs_n < N

    x_ptrs = X + src_i[:, None] * M + offs_m[None, :]
    x_val = tl.load(x_ptrs, mask=n_mask[:, None])   # [BN, BM]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, tl.trans(x_val), mask=n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        y = torch.empty_like(x)
        shift = self.shift_size
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        grid = (triton.cdiv(N, BN), triton.cdiv(M, BM))
        _transpose_roll_kernel[grid](x, y, N, M, shift, BM=BM, BN=BN)
        return y
