import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr,
                     B, M, N, K,
                     BLOCK_K: tl.constexpr):
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    acc = tl.zeros((1,), dtype=out_ptr.dtype.element_ty)

    k_off = tl.arange(0, BLOCK_K)
    x_row = x_ptr + b * M * K + m * K
    y_col = y_ptr + b * K * N + n

    for k0 in tl.range(0, K, BLOCK_K):
        x_tile = tl.load(x_row + (k0 + k_off)).to(out_ptr.dtype.element_ty)
        y_tile = tl.load(y_col + (k0 + k_off) * N).to(out_ptr.dtype.element_ty)
        acc += tl.sum(x_tile * y_tile)

    tl.store(out_ptr + b * M * N + m * N + n + tl.arange(0, 1), acc)


@triton.jit
def _reduce_atomic_kernel(ptr, res_ptr, total_elems, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    vals = tl.load(ptr + offs, mask=mask, other=0.0)
    tl.atomic_add(res_ptr, tl.sum(vals))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        # accumulate in float64 for fp32-tolerance correctness
        result_mat = torch.empty((B, M, N), device=x.device, dtype=torch.float64)

        _bmm_sum_kernel[(B, M, N)](x, y, result_mat, B, M, N, K, BLOCK_K=16)

        res = torch.zeros((1,), device=x.device, dtype=torch.float64)
        total = B * M * N
        BLOCK_SIZE = 1024
        n_blocks = triton.cdiv(total, BLOCK_SIZE)
        _reduce_atomic_kernel[(n_blocks,)](result_mat, res, total, BLOCK_SIZE=BLOCK_SIZE)

        return res.reshape(()).to(x.dtype)
