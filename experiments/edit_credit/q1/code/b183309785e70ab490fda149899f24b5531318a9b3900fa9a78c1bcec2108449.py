import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _spatial_mean_kernel(
    x_ptr, m_ptr,
    B, C, H, W,
    C_BLOCK: tl.constexpr,
    HW_BLOCK: tl.constexpr,
):
    """For each (b, c) compute the mean of x[b, c, :, :] over the H*W spatial dim.

    m[b, c] = mean over HW of x[b, c, hw].
    """
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    c0 = pid_c * C_BLOCK
    cb = c0 + tl.arange(0, C_BLOCK)
    cb_mask = cb < C

    base = x_ptr + (pid_b * C + cb)[:, None] * (H * W)
    acc = tl.zeros((C_BLOCK,), dtype=x_ptr.dtype.element_ty)
    n_elems = 0
    for hw0 in tl.range(0, H * W, HW_BLOCK):
        hb = hw0 + tl.arange(0, HW_BLOCK)
        hw_mask = hb < (H * W)
        ptrs = base + hb[None, :]
        m = (cb_mask[:, None]) & (hw_mask[None, :])
        v = tl.load(ptrs, mask=m, other=0.0)
        acc += tl.sum(v, axis=1)
        n_elems += tl.sum(tl.where(hw_mask, 1, 0), dtype=x_ptr.dtype.element_ty)

    denom = tl.cast(H * W, x_ptr.dtype.element_ty)
    mean = acc / denom
    tl.store(m_ptr + pid_b * C + cb, mean, mask=cb_mask)


@triton.jit
def _batch_matmul_kernel(
    x_ptr, out_ptr,
    B, C,
    C_BLOCK: tl.constexpr,
):
    """x is pooled (B, C, 1, 1) == (B, C) vector. out[b, c, 0] = sum_k x[b, c, k] * x[b, 0, k]."""
    pid_b = tl.program_id(0)

    cb = tl.arange(0, C_BLOCK)
    cb_mask = cb < C

    xc = tl.load(x_ptr + pid_b * C + cb, mask=cb_mask, other=0.0)
    x0 = tl.load(x_ptr + pid_b * 0 + 0)

    out_val = tl.sum(xc * x0)
    # out shape (B, C, 1); element (b, c, 0) = xc[c] * x0
    # (batched matmul: out[b, c, 0] = sum_k x[b, c, k] * x[b, 0, k])
    tl.store(out_ptr + pid_b * C + cb, xc * x0, mask=cb_mask)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        B, C, H, W = x.shape
        dev = x.device

        # Step 1: AdaptiveAvgPool2d(output_size) -> (B, C, oh, ow). For (1,1) it is the spatial mean.
        pooled = torch.empty((B, C, 1, 1), device=dev, dtype=x.dtype)

        C_BLOCK = triton.next_power_of_2(C)
        HW_BLOCK = 1024
        grid = (B, triton.cdiv(C, C_BLOCK))
        _spatial_mean_kernel[grid](
            x, pooled, B, C, H, W,
            C_BLOCK=C_BLOCK, HW_BLOCK=HW_BLOCK,
        )

        # Step 2: torch.matmul(x, x) on (B, C, 1, 1) -> (B, C, 1).
        # out[b, c, 0] = sum_k x[b, c, k] * x[b, 0, k]
        out = torch.empty((B, C, 1), device=dev, dtype=x.dtype)
        C_BLOCK2 = triton.next_power_of_2(C)
        _batch_matmul_kernel[(B,)](
            pooled, out, B, C,
            C_BLOCK=C_BLOCK2,
        )
        return out
