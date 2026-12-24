import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_lt_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    sig = tl.sigmoid(x)
    res = sig < 0.5
    out_ptr = OUT + block_offset
    tl.store(out_ptr, res, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        x = x.contiguous()
        out_c = out.view(-1)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_lt_kernel[grid](x, out_c, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
