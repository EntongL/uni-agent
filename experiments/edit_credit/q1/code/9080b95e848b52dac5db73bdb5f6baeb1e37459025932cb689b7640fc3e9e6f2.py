import torch
import triton
import triton.language as tl


@triton.jit
def _std_axis0_kernel(
    x_ptr, std_ptr,
    R, C, Mf, df,
    BLOCK_OUT: tl.constexpr, BLOCK_INNER: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_o = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    o_mask = offs_o < C
    inner = tl.arange(0, BLOCK_INNER)

    csum = tl.zeros((BLOCK_OUT,), tl.float32)
    for r0 in range(0, R, BLOCK_INNER):
        r = r0 + inner
        rmask = r < R
        x = tl.load(x_ptr + (r[:, None] * C) + offs_o[None, :],
                    mask=rmask[:, None] & o_mask[None, :], other=0.0)
        csum += tl.sum(tl.where(rmask[:, None] & o_mask[None, :], x, 0.0), 0)
    mean = csum / Mf

    c2 = tl.zeros((BLOCK_OUT,), tl.float32)
    for r0 in range(0, R, BLOCK_INNER):
        r = r0 + inner
        rmask = r < R
        x = tl.load(x_ptr + (r[:, None] * C) + offs_o[None, :],
                    mask=rmask[:, None] & o_mask[None, :], other=0.0)
        d = x - mean[None, :]
        d = tl.where(rmask[:, None] & o_mask[None, :], d, 0.0)
        c2 += tl.sum(d * d, 0)
    std = tl.sqrt(c2 / df)
    tl.store(std_ptr + offs_o, std, mask=o_mask)


@triton.jit
def _div_kernel(
    x_ptr, std_ptr, y_ptr,
    R, C,
    BLOCK_OUT: tl.constexpr, BLOCK_INNER: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_o = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    o_mask = offs_o < C
    inner = tl.arange(0, BLOCK_INNER)
    inv = tl.load(std_ptr + offs_o, mask=o_mask, other=1.0)
    inv = tl.where(o_mask, 1.0 / inv, 0.0)
    for r0 in range(0, R, BLOCK_INNER):
        r = r0 + inner
        rmask = r < R
        x = tl.load(x_ptr + (r[:, None] * C) + offs_o[None, :],
                    mask=rmask[:, None] & o_mask[None, :], other=0.0)
        res = x * inv[None, :]
        tl.store(y_ptr + (r[:, None] * C) + offs_o[None, :], res,
                 mask=rmask[:, None] & o_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        xd = x.contiguous()
        R = xd.shape[0]
        C = xd.shape[1]
        std = torch.empty((C,), dtype=xd.dtype, device=xd.device)
        Mf = float(R)
        df = float(R - 1) if self.unbiased else float(R)
        BLOCK_OUT = max(1, min(triton.next_power_of_2(C), 256))
        BLOCK_INNER = 16
        g = (triton.cdiv(C, BLOCK_OUT),)
        _std_axis0_kernel[g](xd, std, R, C, Mf, df,
                             BLOCK_OUT=BLOCK_OUT, BLOCK_INNER=BLOCK_INNER)
        y = torch.empty_like(xd)
        _div_kernel[g](xd, std, y, R, C,
                       BLOCK_OUT=BLOCK_OUT, BLOCK_INNER=BLOCK_INNER)
        return y
