import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_sign_elementwise(x_ptr, o_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # relu(x): max(x, 0)
    relu_x = tl.maximum(x, 0.0)
    # sign(relu_x): relu_x / |relu_x| guarded where nonzero (relu_x in {0, >0})
    abs_rx = tl.abs(relu_x)
    safe_den = tl.where(abs_rx > 0.0, abs_rx, 1.0)
    sign_rx = tl.where(relu_x == 0.0, 0.0, relu_x / safe_den)

    tl.store(o_ptr + offsets, sign_rx, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        out = out.contiguous()
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_sign_elementwise[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
