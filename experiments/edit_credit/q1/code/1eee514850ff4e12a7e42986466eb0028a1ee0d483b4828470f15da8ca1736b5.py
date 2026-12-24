import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _like_maximum_log1p_kernel(X, OUT,
                               max_val, log1p_scale,
                               numel,
                               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    # torch.maximum(x, full_like(x, max_val)) -> elementwise max with scalar max_val
    x_max = tl.maximum(x, max_val.to(x.dtype))
    # log1p(x * log1p_scale)
    y = tl.math.log1p(x_max * log1p_scale)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_val, log1p_scale):
        super().__init__()
        self.input_size = input_size
        self.max_val = float(max_val)
        self.log1p_scale = float(log1p_scale)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        # grid covers all elements; each program handles one tile of BLOCK_SIZE
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _like_maximum_log1p_kernel[grid](
            x, out,
            self.max_val, self.log1p_scale,
            numel,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
