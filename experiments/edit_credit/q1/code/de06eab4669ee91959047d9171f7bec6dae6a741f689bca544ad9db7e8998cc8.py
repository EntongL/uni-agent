import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    x_ptr,          # (B, S, D)
    out_ptr,        # (S, B, D)
    B, S, D,
    p,
    inv_p,
    EPS,
    BLOCK_I: tl.constexpr,
):
    j = tl.program_id(0)   # sequence position
    k = tl.program_id(1)   # feature dim

    offs_i = tl.arange(0, BLOCK_I)
    mask_i = offs_i < B

    # transposed[j, i, k] = x[i, j, k]
    ptrs = x_ptr + (offs_i * S + j) * D + k
    vals = tl.load(ptrs, mask=mask_i, other=0.0)

    vals_abs = tl.abs(vals)
    safe = tl.maximum(vals_abs, 1e-30)
    powered = tl.exp(p * tl.log(safe))
    ss = tl.sum(powered, 0)
    norm = tl.exp(inv_p * tl.log(ss))
    norm = tl.maximum(norm, EPS)

    out_ptrs = out_ptr + (j * B + offs_i) * D + k
    tl.store(out_ptrs, vals / norm, mask=mask_i)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        # Keep self.p raw (no float() coercion): init may hand it as a tensor/list
        # and an exception here would corrupt module state before forward.
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B, S, D = x.shape
        p = self.p
        if isinstance(p, torch.Tensor):
            pv = p.item()
        else:
            pv = p
        if pv == float("inf"):
            inv_p = 0.0
        else:
            inv_p = 1.0 / pv
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)
        BLOCK_I = triton.next_power_of_2(max(1, B))
        grid = (S, D)
        _transpose_normalize_kernel[grid](
            x, out,
            B, S, D,
            pv, inv_p,
            1e-12,
            BLOCK_I=BLOCK_I,
        )
        return out
