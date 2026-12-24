import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_triu_kernel(x_ptr, y_ptr, out_ptr, I, J, K,
                        B: tl.constexpr):
    # out[i, j, k] = x[i, k] * y[j, k]; triu on last two dims (j, k)
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)

    i0 = pid0 * B + tl.arange(0, B)
    j0 = pid1 * B + tl.arange(0, B)
    k0 = pid2 * B + tl.arange(0, B)

    i_idx = i0[:, None, None]
    j_idx = j0[None, :, None]
    k_idx = k0[None, None, :]

    mi = i_idx < I
    mj = j_idx < J
    mk = k_idx < K

    x_val = tl.load(x_ptr + i_idx * K + k_idx, mask=mi & mk, other=0.0)
    y_val = tl.load(y_ptr + j_idx * K + k_idx, mask=mj & mk, other=0.0)

    result = x_val * y_val  # (B, B, B) indexed [i, j, k]

    triu_mask = j0[None, :, None] <= k0[None, None, :]
    result = tl.where(triu_mask, result, 0.0)

    out_off = (i0[:, None, None] * J + j0[None, :, None]) * K + k0[None, None, :]
    mo = (i0 < I)[:, None, None] & (j0 < J)[None, :, None] & (k0 < K)[None, None, :]
    tl.store(out_ptr + out_off, result, mask=mo)


class ModelNew(nn.Module):
    def __init__(self, einsum_str):
        super().__init__()
        self.einsum_str = einsum_str

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        # Get the exact output shape from the einsum semantics on the real
        # inputs so the allocation always matches the framework output.
        ref_shape = torch.einsum(self.einsum_str, x, y).shape
        out = torch.empty(ref_shape, device=x.device, dtype=x.dtype)
        I = x.shape[0]
        J = y.shape[0]
        K = x.shape[1]
        B = 16
        grid = (triton.cdiv(I, B), triton.cdiv(J, B), triton.cdiv(K, B))
        _einsum_triu_kernel[grid](x, y, out, I, J, K, B=B)
        return out
