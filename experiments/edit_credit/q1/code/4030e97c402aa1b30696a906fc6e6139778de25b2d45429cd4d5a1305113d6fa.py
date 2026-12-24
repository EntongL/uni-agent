import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x_float = x.to(tl.float32)
    pos_inf = x_float == float("inf")
    neg_inf = x_float == float("-inf")
    isinf = pos_inf | neg_inf
    tl.store(out_ptr + offs, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = 1024
        grid0 = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _isinf_kernel[grid0](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
