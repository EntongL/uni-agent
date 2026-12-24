import torch
import triton
import triton.language as tl


@triton.jit
def _sum_clone_kernel(x_ptr, out_ptr, M, N,
                      DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Generic reduction of x (M, N) row-major along a single axis, then clone into out.

    When DIM == 0 reduce over M -> out (N,); when DIM == 1 reduce over N -> out (M,).
    Each program owns one element of the reduced output and loads its whole axis.
    """
    pid = tl.program_id(0)
    if DIM == 0:
        # reduce over rows (M); one program per output column
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = tl.arange(0, BLOCK_M)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        acc = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        val = tl.sum(acc, 0)
        out_offs = offs_n
        out_mask = offs_n < N
    else:
        # reduce over cols (N); one program per output row
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        acc = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        val = tl.sum(acc, 1)
        out_offs = offs_m
        out_mask = offs_m < M
    # clone step: copy the reduced value into the output tensor
    tl.store(out_ptr + out_offs, val, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.M = int(input_shape[0])
        self.N = int(input_shape[1])

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        if self.dim == 1:
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
            BLOCK_M = 1
            BLOCK_N = triton.next_power_of_2(N)
            grid = (triton.cdiv(M, BLOCK_M),)
        else:
            out = torch.empty((N,), device=x.device, dtype=x.dtype)
            BLOCK_M = triton.next_power_of_2(M)
            BLOCK_N = 1
            grid = (triton.cdiv(N, BLOCK_N),)
        _sum_clone_kernel[grid](x, out, M, N, DIM=self.dim, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
