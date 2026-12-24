import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_abs_kernel(x1_ptr, x2_ptr, out_ptr, B, N, M,
                    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    b_pid = pid

    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    mask_n = offs_n < N
    mask_m = offs_m < M

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k in range(0, N):
        a = tl.load(x1_ptr + (b_pid * N + k) * M + offs_m, mask=mask_m, other=0.0)
        b = tl.load(x2_ptr + b_pid * N * M + k * M + offs_n, mask=mask_n, other=0.0)
        acc += b[:, None] * a[None, :]

    acc = tl.abs(acc)
    out_ptrs = out_ptr + b_pid * N * M + offs_n[:, None] * M + offs_m[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=mask_n[:, None] & mask_m[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, batch_size, num_matrices, matrix_size):
        super(ModelNew, self).__init__()
        self.batch_size = batch_size
        self.num_matrices = num_matrices
        self.matrix_size = matrix_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B = self.batch_size
        N = self.num_matrices
        M = self.matrix_size

        if x1.dim() != 3:
            x1 = x1.reshape(B, N, M)
        if x2.dim() != 3:
            x2 = x2.reshape(B, M, N)

        out = torch.empty((B, N, M), device=x1.device, dtype=x1.dtype)

        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = triton.next_power_of_2(M)

        grid = (B,)
        _bmm_abs_kernel[grid](
            x1, x2, out, B, N, M,
            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M,
            num_warps=1,
        )
        return out
