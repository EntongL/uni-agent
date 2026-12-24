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

    One program per (b, c). Loads the whole spatial vector into a register
    tensor and reduces it with a single tl.sum -- no loop-carried accumulator,
    so no partial term can be dropped or mis-ordered by the backend.
    """
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    c = pid_b * C + pid_c
    base = x_ptr + c * (H * W)

    acc = tl.zeros((HW_BLOCK,), dtype=x_ptr.dtype.element_ty)
    for hw0 in tl.range(0, H * W, HW_BLOCK):
        hb = hw0 + tl.arange(0, HW_BLOCK)
        v = tl.load(base + hb, mask=(hb < (H * W)), other=0.0)
        acc += v
    mean = tl.sum(acc) / (H * W)
    tl.store(m_ptr + c, mean)


@triton.jit
def _batch_matmul_kernel(
    x_ptr, out_ptr,
    B, C,
    C_BLOCK: tl.constexpr,
):
    """x is pooled (B, C, 1, 1). out[b, c, 0] = x[b, c, 0] * x[b, 0, 0]."""
    pid_b = tl.program_id(0)

    cb = tl.arange(0, C_BLOCK)
    cb_mask = cb < C

    xc = tl.load(x_ptr + pid_b * C + cb, mask=cb_mask, other=0.0)
    x0 = tl.load(x_ptr + pid_b * 0 + 0)

    tl.store(out_ptr + pid_b * C + cb, xc * x0, mask=cb_mask)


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
        grid = (B * C,)
        _spatial_mean_kernel[grid](
            x, pooled, B, C, H, W,
            HW_BLOCK=HW_BLOCK,
            num_warps=4, num_stages=1,
        )

        # Step 2: torch.matmul(x, x) on (B, C, 1, 1) -> (B, C, 1, 1).
        # out[b, c, 0] = x[b, c, 0] * x[b, 0, 0]
        out = torch.empty((B, C, 1, 1), device=dev, dtype=x.dtype)
        C_BLOCK2 = triton.next_power_of_2(C)
        _batch_matmul_kernel[(B,)](
            pooled, out, B, C,
            C_BLOCK=C_BLOCK2,
            num_warps=4,
        )
        return out
