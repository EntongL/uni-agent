import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(x_ptr, out_ptr, out_width, total_elements, BLOCK_SIZE: tl.constexpr):
    # x has shape [batch, 2 * out_width]
    # silu applied to whole x, then GLU(dim=1) splits last dim in half:
    # result = silu(x)[:, :out_width] * silu(x)[:, out_width:]
    pid = tl.program_id(0)
    # Each program handles one batch row
    row_offset = pid * 2 * out_width
    # Load first half
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < out_width
    a = tl.load(x_ptr + row_offset + offs, mask=mask, other=0.0)
    b = tl.load(x_ptr + row_offset + out_width + offs, mask=mask, other=0.0)
    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_a = a * tl.sigmoid(a)
    silu_b = b * tl.sigmoid(b)
    result = silu_a * silu_b
    tl.store(out_ptr + pid * out_width + offs, result, mask=mask)


def _next_pow2(n):
    result = 1
    while result < n:
        result *= 2
    return result


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_width = in_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.out_width), device=x.device, dtype=x.dtype)
        out_width = self.out_width
        BLOCK_SIZE = _next_pow2(out_width)
        grid = (x.shape[0],)
        _silu_glu_kernel[grid](x, out, out_width, out.numel(), BLOCK_SIZE=BLOCK_SIZE)
        return out
