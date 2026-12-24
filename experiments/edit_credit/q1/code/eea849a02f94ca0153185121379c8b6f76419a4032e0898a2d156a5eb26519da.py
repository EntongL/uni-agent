import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_chain_kernel(x_ptr, out_ptr, n_elements, num_params, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # First iteration: isneginf
    neg_inf = tl.full([BLOCK_SIZE], float('-inf'), dtype=tl.float32)
    result = (x == neg_inf).to(tl.float32)
    # Subsequent iterations: isneginf of a bool/float result is always 0
    # since bool values (0.0, 1.0) are never -inf
    for i in range(1, num_params):
        # result values are 0.0 or 1.0, never -inf
        result = (result == neg_inf).to(tl.float32)
    tl.store(out_ptr + offs, result.to(tl.int8), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        num_params = len(self.params)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        _isneginf_chain_kernel[grid](x, out, n_elements, num_params, BLOCK_SIZE=BLOCK_SIZE)
        return out
