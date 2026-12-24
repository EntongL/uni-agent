import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = x.to(tl.float32)
    pos_inf = tl.full((), float("inf"), tl.float32)
    neg_inf = tl.full((), float("-inf"), tl.float32)
    inf = (x == pos_inf) | (x == neg_inf)
    tl.store(out_ptr + offsets, inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        out = torch.empty(x_in.shape, dtype=torch.bool, device=x.device)
        n_elements = x_in.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_kernel[grid](x_in, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
