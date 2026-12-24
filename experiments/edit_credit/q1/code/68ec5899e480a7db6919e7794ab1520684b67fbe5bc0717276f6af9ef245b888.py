import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_remainder_kernel(Xp, Yp, Op, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(Xp + offsets, mask=mask)
    y = tl.load(Yp + offsets, mask=mask)
    mx = tl.maximum(x, y)
    # torch.remainder(mx, 2) = mx - 2 * trunc(mx / 2)
    # For positive: trunc == floor. Use mul by 0.5 (exact) then floor.
    half = mx * 0.5
    q = tl.math.floor(half)
    r = mx - q * 2.0
    tl.store(Op + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        op = torch.empty_like(x)
        x_1d = x.contiguous().view(-1)
        y_1d = y.contiguous().view(-1)
        op_1d = op.view(-1)
        n_elements = x_1d.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _max_remainder_kernel[grid](x_1d, y_1d, op_1d, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return op


def get_init_inputs():
    return []


def get_inputs():
    x = torch.tensor([1, 2, 3, 4], dtype=torch.float32)
    y = torch.tensor([4, 3, 2, 1], dtype=torch.float32)
    return [x, y]
