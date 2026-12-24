import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, N, half, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements = N, output size = N // 2
    # each program handles a tile of the output
    out_idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = out_idx < half
    # input is split: first half and second half
    a = tl.load(x_ptr + out_idx, mask=mask, other=0.0)
    b = tl.load(x_ptr + half + out_idx, mask=mask, other=0.0)
    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)
    result = a * tl.sigmoid(b)
    tl.store(out_ptr + out_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = x.numel()
        half = N // 2
        out = torch.empty(shape[:-1], dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(half, BLOCK),)
        _relu6_glu_kernel[grid](x, out, N, half, BLOCK=BLOCK)
        return out
