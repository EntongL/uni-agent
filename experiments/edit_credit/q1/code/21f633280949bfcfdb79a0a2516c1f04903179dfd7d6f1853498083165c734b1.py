import torch
import triton
import triton.language as tl


@triton.jit
def _isinf_relu_kernel(X, Y, TOTAL_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL_ELEMENTS
    x = tl.load(X + offs, mask=mask)
    result = tl.where(tl.abs(x) == float('inf'), 1.0, 0.0)
    result = tl.maximum(result, 0.0)
    tl.store(Y + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        total_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _isinf_relu_kernel[grid](x, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
