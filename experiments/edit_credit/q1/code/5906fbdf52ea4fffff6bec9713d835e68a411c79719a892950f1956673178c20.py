import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_mul_kernel(X_ptr, OUT_ptr,
                              M, N,
                              BLOCK_M: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    # Load full column
    x_col = tl.load(X_ptr + offs_m * N + pid_n, mask=mask_m, other=0.0)
    # Count nonzeros along dim 0
    cnt = tl.sum((x_col != 0).to(tl.int64))
    # Multiply each element by count
    result = x_col * cnt.to(x_col.dtype)
    tl.store(OUT_ptr + offs_m * N + pid_n, result, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        _count_nonzero_mul_kernel[(N,)](x, out, M, N, BLOCK_M=BLOCK_M)
        return out
