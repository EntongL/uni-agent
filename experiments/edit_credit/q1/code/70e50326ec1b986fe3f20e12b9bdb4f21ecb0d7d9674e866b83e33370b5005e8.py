import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(x_ptr, out_ptr,
                      R, C, K,
                      sx0, sx1, sx2,
                      BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r_off = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    k_off = tl.arange(0, BLOCK_K)

    r_mask = r_off < R
    c_mask = c_off < C
    k_mask = k_off < K

    prod_val = tl.full((BLOCK_R, BLOCK_C), 1.0, dtype=x_ptr.dtype.element_ty)
    for ks in range(0, K, BLOCK_K):
        kk = ks + k_off
        km = (kk < K)
        x_off = (r_off[:, None, None] * sx0 + c_off[None, :, None] * sx1 + kk[None, None, :] * sx2)
        m3 = r_mask[:, None, None] & c_mask[None, :, None] & km[None, None, :]
        xv = tl.load(x_ptr + x_off, mask=m3, other=1.0)
        prod_val = prod_val * tl.sum(xv, axis=2)

    tri_mask = (c_off[None, :] <= r_off[:, None]) & r_mask[:, None] & c_mask[None, :]
    prod_val = tl.where(tri_mask, prod_val, 0.0)

    out_off = r_off[:, None] * C + c_off[None, :]
    tl.store(out_ptr + out_off, prod_val, mask=r_mask[:, None] & c_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        R, C, K = x.shape
        out = torch.empty((R, C), dtype=x.dtype, device=x.device)
        BLOCK_K = 32
        sx0, sx1, sx2 = x.stride()
        grid = (triton.cdiv(R, 1), triton.cdiv(C, 1))
        _prod_tril_kernel[grid](x, out, R, C, K, sx0, sx1, sx2,
                                BLOCK_R=1, BLOCK_C=1, BLOCK_K=BLOCK_K)
        return out
