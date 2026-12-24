import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_or_kernel(x_ptr, y_ptr, out_ptr,
                       I, J, K,
                       BLOCK_J: tl.constexpr, BLOCK_K: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    k = tl.program_id(2)

    j_off = j * BLOCK_J + tl.arange(0, BLOCK_J)
    k_off = k * BLOCK_K + tl.arange(0, BLOCK_K)

    x_mask = j_off < J
    y_mask = k_off < K

    xv = tl.load(x_ptr + i * J + j_off, mask=x_mask, other=0)
    yv = tl.load(y_ptr + i * K + k_off, mask=y_mask, other=0)

    prod = xv[:, None] * yv[None, :]

    # logical_or(result, result) == result
    res = tl.where(prod != 0, 1, 0)

    out_off = (i * J + j_off)[:, None] * K + k_off[None, :]
    out_mask = x_mask[:, None] & y_mask[None, :]
    tl.store(out_ptr + out_off, res, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        I, J = x.shape
        K = y.shape[1]
        out = torch.empty((I, J, K), dtype=x.dtype, device=x.device)

        BLOCK_J = 16
        BLOCK_K = 16
        grid = (I, triton.cdiv(J, BLOCK_J), triton.cdiv(K, BLOCK_K))
        _einsum_or_kernel[grid](x, y, out, I, J, K,
                                BLOCK_J=BLOCK_J, BLOCK_K=BLOCK_K)
        return out
