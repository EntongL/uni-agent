import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, OUT, H, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    row = pid
    col = offs

    xrow = X + row * (2 * H)
    a = tl.load(xrow + col)
    b = tl.load(xrow + H + col)

    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)

    sig = 1.0 / (1.0 + tl.exp(-b))
    out = a * sig

    tl.store(OUT + row * H + col, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        H = x.shape[-1] // 2
        M = x.numel() // (2 * H)
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(H)
        grid = (M,)
        _relu6_glu_kernel[grid](x, out, H, M, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(x.shape[:-1] + (H,))
