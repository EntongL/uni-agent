import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_cosine_kernel(x_ptr, y_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + row * N + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    dot = tl.sum(x * y)
    norm_x = tl.sqrt(tl.sum(x * x))
    norm_y = tl.sqrt(tl.sum(y * y))
    denom = norm_x * norm_y + eps
    result = dot / denom
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        batch = x.shape[0]
        n = x.numel() // batch
        out = torch.empty(batch, dtype=x.dtype, device=x.device)
        _relu_cosine_kernel[(batch,)](x, y, out, n, 1e-8, BLOCK=triton.next_power_of_2(n))
        return out
