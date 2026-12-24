import torch
import triton
import triton.language as tl


@triton.jit
def _sum_reduce_2d_kernel(
    in_ptr,
    out_ptr,
    R,
    K,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Sum a contiguous 2D (R, K) tensor along dim0 -> (K,).

    R is the reduction (row) length, K is the kept (col) length.
    One output program per K tile; loops over R in tiles of BLOCK_R.
    """
    pid = tl.program_id(0)
    offs_k = pid * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K

    acc = tl.zeros((BLOCK_K,), dtype=in_ptr.dtype.element_ty)
    for r0 in range(0, R, BLOCK_R):
        offs_r = r0 + tl.arange(0, BLOCK_R)
        r_mask = offs_r < R
        mask = r_mask[:, None] & k_mask[None, :]
        x = tl.load(in_ptr + offs_r[:, None] * K + offs_k[None, :], mask=mask)
        acc += tl.sum(x, 0)

    tl.store(out_ptr + offs_k, acc, mask=k_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        R, K = x.shape

        if dim == 0:
            r_len, k_len = R, K
            out_shape = (K,)
        else:
            r_len, k_len = K, R
            out_shape = (R,)

        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        BLOCK_R = 32
        BLOCK_K = 64
        grid = (triton.cdiv(k_len, BLOCK_K),)
        _sum_reduce_2d_kernel[grid](
            x, out,
            r_len, k_len,
            BLOCK_R=BLOCK_R, BLOCK_K=BLOCK_K,
        )
        return out
