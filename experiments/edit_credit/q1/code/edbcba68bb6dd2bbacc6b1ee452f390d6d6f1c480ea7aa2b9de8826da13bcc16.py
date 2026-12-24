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
    """m[b, c] = mean over the H*W spatial dim of x[b, c, :, :].

    Loads a full (C_BLOCK, HW) register tile per program and reduces it with a
    single tl.sum so the accumulation is a deterministic tree reduction (no
    loop-carried dependency that the NPU backend can mis-associate).
    """
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    cb = pid_c * C_BLOCK + tl.arange(0, C_BLOCK)
    hw = tl.arange(0, HW_BLOCK)

    ptrs = x_ptr + (pid_b * C + cb)[:, None] * (H * W) + hw[None, :]
    m = (cb < C)[:, None] & (hw < (H * W))[None, :]
    tile = tl.load(ptrs, mask=m, other=0.0)
    s = tl.sum(tile, axis=1)
    mean = s / (H * W)
    tl.store(m_ptr + pid_b * C + cb, mean, mask=(cb < C))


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
        HW_BLOCK = 4096
        C_BLOCK = 8
        grid = (B, triton.cdiv(C, C_BLOCK))
        _spatial_mean_kernel[grid](
            x, pooled, B, C, H, W,
            C_BLOCK=C_BLOCK, HW_BLOCK=HW_BLOCK,
            num_warps=8,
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
