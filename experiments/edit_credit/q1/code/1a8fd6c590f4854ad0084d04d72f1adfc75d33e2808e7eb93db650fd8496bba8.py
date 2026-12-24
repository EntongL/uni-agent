import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = p * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < numel).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=offs < numel).to(tl.float32)
    d = tl.maximum(x, 0.0) - y
    tl.store(out_ptr + p, tl.sum(d * d) / numel)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        numel = x.numel()
        BLOCK = 64
        nprog = numel // BLOCK
        if nprog > 256:
            nprog = 256
        out = torch.empty(nprog, device=x.device, dtype=torch.float32)
        _relu_mse_kernel[(nprog,)](x, y, out, numel, BLOCK=BLOCK)
        return (out.sum() / nprog).to(x.dtype)
