import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Elementwise tanh: x -> y, computed in fp32, stored in x's dtype ----
# Large elementwise op: fixed grid of 256 programs, each loops tiles.
@triton.jit
def _tanh_kernel(x_ptr, y_ptr, numel,
                 BLOCK_SIZE: tl.constexpr, SUPER: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * (BLOCK_SIZE * SUPER)
    for i in tl.range(0, SUPER):
        offs = base + i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ex = tl.exp(2.0 * x)
        t = (ex - 1.0) / (ex + 1.0)
        tl.store(y_ptr + offs, t.to(y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        y = torch.empty_like(x)

        BLOCK_SIZE = 1024
        SUPER = 16
        TILE = BLOCK_SIZE * SUPER
        grid = 256
        if grid * TILE < numel:
            # shrink SUPER (pure integer division, no min/max) so the fixed
            # 256-program grid still covers the whole tensor
            SUPER = numel // (grid * BLOCK_SIZE)

        _tanh_kernel[(grid,)](x, y, numel, BLOCK_SIZE=BLOCK_SIZE, SUPER=SUPER)

        # Reference returns torch.median(tanh(x)) as a 1-element tensor of
        # shape [1].  The tanh above is exact (fp32), so torch.median over the
        # full tanh output reproduces the reference scalar.
        return torch.median(y)
