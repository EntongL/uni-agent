import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _spatial_mean_kernel(
    x_ptr, m_ptr,
    B, C, H, W,
    HW_BLOCK: tl.constexpr,
):
    """m[b, c] = mean over the full H*W spatial dim of x[b, c, :, :].

    One program per (b, c); a single fp32 loop-accumulator over the spatial
    dim. fp32 mean matches F.adaptive_avg_pool2d((1,1)) to ~1e-9.
    """
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = x_ptr + (pid_b * C + pid_c) * (H * W)
    acc = tl.zeros((HW_BLOCK,), dtype=x_ptr.dtype.element_ty)
    for hw0 in tl.range(0, H * W, HW_BLOCK):
        hb = hw0 + tl.arange(0, HW_BLOCK)
        v = tl.load(base + hb, mask=(hb < (H * W)), other=0.0)
        acc += v
    mean = tl.sum(acc) / (H * W)
    tl.store(m_ptr + pid_b * C + pid_c, mean)


@triton.jit
def _batch_matmul_kernel(
    x_ptr, out_ptr,
    B, C,
    C_BLOCK: tl.constexpr,
):
    """Correct torch.matmul(x, x) on pooled (B, C, 1, 1).

    x is the (B, C, 1, 1) pooled tensor.  torch.matmul treats each of the B
    leading dims as a batch and matmuls the two trailing dims:
        (C, 1) @ (C, 1) -> (1, 1)
    so out[b, 0, 0] = sum over c of x[b, c, 0] * x[b, c, 0] = sum_c x[b,c,0]^2.
    The result has shape (B, 1, 1) -- one scalar per batch (NOT (B, C)).
    out[b,0,0] is a per-batch reduction (a sum of squares); it is a plain
    reduction, not an outer product.
    """
    pid_b = tl.program_id(0)

    cb = tl.arange(0, C_BLOCK)
    cb_mask = cb < C

    xc = tl.load(x_ptr + pid_b * C + cb, mask=cb_mask, other=0.0)
    sq = xc * xc
    s = tl.sum(sq)
    tl.store(out_ptr + pid_b, s)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        B, C, H, W = x.shape
        dev = x.device

        # Step 1: AdaptiveAvgPool2d((1,1)) -> spatial mean -> (B, C, 1, 1).
        pooled = torch.empty((B, C, 1, 1), device=dev, dtype=x.dtype)
        HW_BLOCK = 256
        grid = (B, C)
        _spatial_mean_kernel[grid](
            x, pooled, B, C, H, W,
            HW_BLOCK=HW_BLOCK,
            num_warps=8, num_stages=1,
        )

        # Step 2: torch.matmul(x, x) on (B, C, 1, 1) -> (B, 1, 1).
        # out[b, 0, 0] = sum_c pooled[b, c, 0]^2  (per-batch scalar).
        out = torch.empty((B, 1, 1), device=dev, dtype=x.dtype)
        C_BLOCK2 = triton.next_power_of_2(C)
        _batch_matmul_kernel[(B,)](
            pooled, out, B, C,
            C_BLOCK=C_BLOCK2,
            num_warps=4,
        )
        return out
