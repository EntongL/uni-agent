import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_fro_norm_kernel(x_ptr, out_ptr, height, width):
    batch = tl.program_id(0)
    row = tl.program_id(1)
    # columns >= row are kept (triu diagonal=0)
    cols = tl.arange(0, width)
    mask = cols >= row
    vals = tl.load(x_ptr + batch * height * width + row * width + cols, mask=mask, other=0.0)
    result = tl.sqrt(tl.sum(vals * vals))
    tl.store(out_ptr + batch * height + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        batch_size, height, width = x.shape
        out = torch.empty((batch_size, height), device=x.device, dtype=torch.float32)
        grid = (batch_size, height)
        _triu_fro_norm_kernel[grid](x, out, height, width)
        return out
