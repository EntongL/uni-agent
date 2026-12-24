import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(X, OUT, d1, dim_size, NBLK, KBLK):
    # X contiguous [d0, d1, dim_size]; OUT [d0, d1] contiguous row-major.
    # X flat addr = (i*d1 + j)*dim_size + k. OUT addr = i*d1 + j.
    r = tl.program_id(0)
    c = tl.program_id(1)

    R0 = r * NBLK
    C0 = c * KBLK
    i_off = tl.arange(0, NBLK)
    j_off = tl.arange(0, KBLK)
    k_off = tl.arange(0, dim_size)

    iG = R0 + i_off
    jG = C0 + j_off

    x_ptrs = X + (iG[:, None, None] * d1 + jG[None, :, None]) * dim_size + k_off[None, None, :]
    vals = tl.load(x_ptrs)                          # [NBLK, KBLK, dim_size]
    prod = tl.sum(vals, axis=2)                     # [NBLK, KBLK]

    # lower-triangular mask on OUT 2D: j_global <= i_global
    mask = jG[None, :] <= iG[:, None]
    prod = tl.where(mask, prod, 0.0)

    o_ptrs = OUT + iG[:, None] * d1 + jG[None, :]
    tl.store(o_ptrs, prod)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        d0, d1, d2 = x.shape
        dim_size = d2
        out = torch.empty((d0, d1), dtype=x.dtype, device=x.device)

        NBLK = max(1, triton.next_power_of_2(d0))
        KBLK = max(1, triton.next_power_of_2(d1))
        grid = (triton.cdiv(d0, NBLK), triton.cdiv(d1, KBLK))
        _prod_tril_kernel[grid](x, out, d1, dim_size, NBLK, KBLK)
        return out
