import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool1d_mean_kernel(
    x_ptr,            # *f32, shape (B, C, W)
    out_ptr,          # *f32, shape (B, C, 1, 1)
    B, C, W,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)   # over B*C
    b = row // C
    c = row % C

    base = x_ptr + (b * C + c) * W
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    vals = tl.load(base + offs, mask=mask, other=0.0)
    total = tl.sum(vals, axis=0)
    mean = total / W

    obase = out_ptr + (b * C + c)
    tl.store(obase, mean)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, W = x.shape
        out = torch.empty((B, C, 1, 1), device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(W)
        _adaptive_avgpool1d_mean_kernel[(B * C,)](
            x, out, B, C, W, BLOCK_W=BLOCK_W
        )
        return out
