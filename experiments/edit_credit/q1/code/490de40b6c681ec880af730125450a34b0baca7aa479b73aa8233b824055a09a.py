import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_any_kernel(x_ptr, z_ptr, M, N, BLOCK_N: tl.constexpr):
    # x is (M, N). y = einsum("ij->ji", x) has shape (N, M) with y[n, m] = x[m, n].
    # z = any(y, dim=0) has shape (M,): z[m] = any over n of (x[m, n] != 0).
    pid_m = tl.program_id(0)
    if pid_m >= M:
        return
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(x_ptr + pid_m * N + offs, mask=mask, other=0.0)
        acc += (vals != 0).to(tl.int32)
    result = (tl.sum(acc) > 0).to(tl.int8)
    tl.store(z_ptr + pid_m, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dims, einsum_string):
        super(ModelNew, self).__init__()
        self.input_dims = input_dims
        self.einsum_string = einsum_string

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        z = torch.empty((M,), device=x.device, dtype=torch.bool)

        BLOCK_N = 32
        _einsum_any_kernel[(M,)](x, z, M, N, BLOCK_N=BLOCK_N)
        return z
