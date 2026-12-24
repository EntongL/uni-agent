import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr,
    mean_ptr,
    out_ptr,
    B, C, H, W,
    OUT_ROWS,
    BLOCK: tl.constexpr,
    C_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < OUT_ROWS

    r = offs // (H * W)
    hw = offs % (H * W)
    x_off = r * (C * H * W) + hw
    m = tl.load(mean_ptr)
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for c0 in tl.static_range(0, C_BLOCK):
        c = c0 + tl.arange(0, 1)
        vals = tl.load(x_ptr + x_off[:, None] + c[None, :] * (H * W),
                       mask=mask[:, None], other=0.0)
        acc += tl.sum(vals, axis=1)
    out = acc / C + m
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        if x.dim() != 4:
            x = self.flatten(x)
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        OUT_ROWS = B * H * W
        BLOCK = 128
        grid = (triton.cdiv(OUT_ROWS, BLOCK),)
        _flatten_mean_kernel[grid](
            x, self.mean, out,
            B, C, H, W, OUT_ROWS,
            BLOCK=BLOCK,
            C_BLOCK=C,
        )
        return out
