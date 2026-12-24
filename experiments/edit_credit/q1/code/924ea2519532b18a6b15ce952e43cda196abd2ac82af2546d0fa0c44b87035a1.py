import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_log1p_kernel(X, OUT, threshold, factor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=0.0)
    ge = (x >= threshold).to(tl.float32)
    # log1p(v) == log(v + 1); here v = ge * factor
    y = tl.log(ge * factor + 1.0)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold, factor):
        super().__init__()
        self.threshold = threshold
        self.factor = factor

    def forward(self, x):
        x_c = x.contiguous()
        OUT = torch.empty(x_c.shape, dtype=torch.float32, device=x.device)
        n_elements = x_c.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_log1p_kernel[grid](x_c, OUT, self.threshold, self.factor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return OUT.view(x.shape)
