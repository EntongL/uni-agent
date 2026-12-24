import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK_SIZE, n_elements, num_programs * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # relu(x) = max(x, 0)
        y = tl.maximum(x, tl.zeros((), dtype=x.dtype))
        # isinf of relu(x): true when y is +inf (relu can't produce -inf)
        res = y == tl.full((), float("inf"), dtype=x.dtype)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _relu_isinf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
