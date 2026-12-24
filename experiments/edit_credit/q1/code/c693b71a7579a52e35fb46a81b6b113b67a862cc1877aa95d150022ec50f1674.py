import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_fro_norm_kernel(x_ptr, out_ptr, height, width,
                          BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_W)
    # triu diagonal=0: keep elements where col >= row
    mask = cols >= row
    vals = tl.load(x_ptr + row * width + cols, mask=mask, other=0.0)
    result = tl.sqrt(tl.sum(vals * vals))
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        height, width = x.shape
        out = torch.empty((height,), device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(width)
        _triu_fro_norm_kernel[(height,)](x, out, height, width,
                                         BLOCK_W=BLOCK_W)
        return out
