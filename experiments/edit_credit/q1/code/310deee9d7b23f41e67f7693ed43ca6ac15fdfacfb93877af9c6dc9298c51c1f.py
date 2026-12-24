import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mul_kernel(X, W, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    # 1D fused elementwise: OUT[i] = relu(X[i]) * scalar(W)
    # Each program handles BLOCK_SIZE consecutive elements; loop over tiles
    # with tl.program_id(0) as the tile base to stay within launch limits.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    w = tl.load(W)
    res = tl.maximum(x, 0.0) * w
    tl.store(OUT + offsets, res, mask=mask)


def _next_pow2(n):
    return max(1, triton.next_power_of_2(n))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, weight):
        out = torch.empty_like(x)
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        n_elements = x_flat.numel()

        BLOCK_SIZE = 1024
        # tile count must cover all elements; launch one program per BLOCK_SIZE tile
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_mul_kernel[grid](x_flat, weight, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
