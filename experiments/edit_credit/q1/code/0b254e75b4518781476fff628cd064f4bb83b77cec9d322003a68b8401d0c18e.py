import torch
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_multiply_kernel(x_ptr, y_ptr, out_ptr, total_elements, scaling_factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    x_vals = tl.load(x_ptr + offs, mask=mask)
    y_vals = tl.load(y_ptr + offs, mask=mask)
    result = x_vals * y_vals * scaling_factor
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def forward(self, x, y, dim, scaling_factor):
        M, N = x.shape
        out = torch.empty(M, 1, N, dtype=x.dtype, device=x.device)
        total_elements = M * N
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _unsqueeze_multiply_kernel[grid](x, y, out, total_elements, scaling_factor, BLOCK_SIZE)
        return out
