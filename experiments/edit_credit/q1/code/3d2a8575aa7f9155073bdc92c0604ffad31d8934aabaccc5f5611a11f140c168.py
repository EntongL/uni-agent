import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_eq_clamp_kernel(x_ptr, out_ptr, n_elements,
                               min_value, eq_value, eq_threshold,
                               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.maximum(x, min_value)
    eq = (x == eq_value)
    xf = eq.to(tl.float32)
    xf = tl.maximum(xf, eq_threshold)
    tl.store(out_ptr + offsets, xf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_value, eq_value, eq_threshold):
        super().__init__()
        self.min_value = min_value
        self.eq_value = eq_value
        self.eq_threshold = eq_threshold

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clamp_min_eq_clamp_kernel[grid](
            x, out, n_elements,
            self.min_value, self.eq_value, self.eq_threshold,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


def get_inputs():
    x = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [0.5, 5, 0.7]
