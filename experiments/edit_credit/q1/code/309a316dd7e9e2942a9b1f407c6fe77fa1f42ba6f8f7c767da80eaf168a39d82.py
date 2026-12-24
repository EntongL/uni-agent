import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_relu_kernel(X, Out, N_ELEMENTS, BLOCK: tl.constexpr):
    # Fixed grid of 256 programs; each loops over tiles
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    tile_size = (N_ELEMENTS + nprog - 1) // nprog
    start = pid * tile_size
    end = tl.minimum(start + tile_size, N_ELEMENTS)
    for i in range(start, end, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < end
        x = tl.load(X + offs, mask=mask)
        result = tl.where(tl.isinf(x), 1.0, 0.0)
        result = tl.maximum(result, 0.0)
        tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _isinf_relu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
