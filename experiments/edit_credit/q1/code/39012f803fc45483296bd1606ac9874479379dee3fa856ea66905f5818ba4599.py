import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(
    x_ptr, out_ptr,
    R, C,
    R_BLOCK, C_BLOCK,
):
    # x logical 2D [R, C]: x[i, k].  out [R, C]: out[k, i].
    # out[k, i] = sum_{j=0..k} x[i, j].
    # cumsum axis = C (x contiguous inner axis).
    # Fixed grid along i; each program loops over C blocks, carrying the
    # running sum so the cumsum stays contiguous across blocks.
    pid = tl.program_id(0)
    offs_i = pid * R_BLOCK + tl.arange(0, R_BLOCK)
    imask = offs_i < R

    carry = tl.zeros((R_BLOCK,), dtype=x_ptr.dtype.element_ty)
    for c0 in range(0, C, C_BLOCK):
        offs_k = c0 + tl.arange(0, C_BLOCK)
        kmask = offs_k < C
        lmask = imask[:, None] & kmask[None, :]
        x_ptrs = x_ptr + offs_i[:, None] * C + offs_k[None, :]
        row = tl.load(x_ptrs, mask=lmask, other=0.0)
        acc = tl.cumsum(row, axis=1) + carry[:, None]
        # store out[k, i] = acc[i, k]  (transposed store)
        o_ptrs = out_ptr + offs_k[:, None] * R + offs_i[None, :]
        tl.store(o_ptrs, tl.trans(acc), mask=kmask[:, None] & imask[None, :])
        carry += tl.sum(row, axis=1)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[self.dim1]
        C = x.shape[self.dim2]
        out = torch.empty((R, C), device=x.device, dtype=x.dtype)
        R_BLOCK = min(triton.next_power_of_2(R), 64)
        C_BLOCK = min(triton.next_power_of_2(C), 128)
        _transpose_cumsum_kernel[(triton.cdiv(R, R_BLOCK),)](
            x, out, R, C, R_BLOCK, C_BLOCK,
        )
        return out
