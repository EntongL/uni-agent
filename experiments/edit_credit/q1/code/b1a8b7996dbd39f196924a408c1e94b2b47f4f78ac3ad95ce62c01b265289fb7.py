import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, Out,
                         n_elements,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # offs indexes the flattened flipped-output position (row-major).
    # output flat o corresponds to input flat (n_elements - 1 - o).
    in_off = (n_elements - 1) - offs

    xf = tl.load(X + in_off, mask=mask)
    sig = tl.sigmoid(xf)
    tl.store(Out + offs, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _flip_sigmoid_kernel[grid](x, out,
                                   n_elements,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return out
