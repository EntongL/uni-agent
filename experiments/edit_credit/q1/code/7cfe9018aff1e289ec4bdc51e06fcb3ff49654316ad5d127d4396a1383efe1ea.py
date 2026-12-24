import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.full([BLOCK_SIZE], False, dtype=tl.int8)
    # Check for negative infinity: x == float('-inf')
    neg_inf = tl.full([BLOCK_SIZE], float('-inf'), dtype=tl.float32)
    is_neg_inf = (x == neg_inf).to(tl.int8)
    tl.store(out_ptr + offs, is_neg_inf, mask=mask)


@triton.jit
def _isneginf_bool_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # x is now a boolean/int8 tensor from previous isneginf
    # isneginf of a non-float tensor is always False
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    result = tl.zeros([BLOCK_SIZE], dtype=tl.int8)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        num_params = len(self.params)
        # First iteration: compute isneginf of x
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        # First pass: isneginf on original float tensor
        out1 = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        _isneginf_kernel[grid](x, out1, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        # Subsequent iterations: isneginf on boolean result is always False
        for i in range(1, num_params):
            out_next = torch.empty(x.shape, dtype=torch.int8, device=x.device)
            _isneginf_bool_kernel[grid](out1, out_next, n_elements, BLOCK_SIZE=BLOCK_SIZE)
            out1 = out_next

        # Convert to proper boolean tensor matching torch.isneginf output
        return out1.to(torch.bool)
