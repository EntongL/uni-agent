import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # isneginf: element is negative infinity (finite values -> False)
    res = (x == float('-inf')).to(tl.int1)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        out = torch.empty(x_flat.shape, dtype=torch.bool, device=x.device)
        n = x_flat.numel()
        if n > 0:
            BLOCK_SIZE = 128
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _isneginf_kernel[grid](x_flat, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
