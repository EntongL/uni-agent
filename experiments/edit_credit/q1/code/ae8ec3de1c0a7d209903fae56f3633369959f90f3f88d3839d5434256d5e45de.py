import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < n_elements
    x = tl.load(x_ptr + block_offsets, mask=mask)
    # sigmoid(x) / divisor, computed in fp32 for precision
    xsig = tl.sigmoid(x.to(tl.float32))
    result = xsig / divisor
    # cast back to input dtype on store via out_ptr element type
    tl.store(out_ptr + block_offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor: float):
        super().__init__()
        self.divisor = divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_div_kernel[grid](x, out, n_elements, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return out
