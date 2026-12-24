import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, N, H, W, C: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (n, h, w-block)
    wb = W // BLOCK
    n = pid // (H * wb)
    rem = pid % (H * wb)
    h = rem // wb
    wblk = rem % wb
    w0 = wblk * BLOCK
    offs_w = tl.arange(0, BLOCK)
    offs_c = tl.arange(0, C)
    # load [C, BLOCK]
    base = X + (n * C + 0) * (H * W) + h * W + w0
    vals = tl.load(base + offs_c[:, None] * (H * W) + offs_w[None, :])
    vals = tl.maximum(vals, 0.0)  # relu
    inner = 0.7978845608028654 * (vals + 0.044715 * vals * vals * vals)
    gelu = 0.5 * vals * (1.0 + tl.math.tanh(inner))
    result = tl.max(gelu, axis=0)  # [BLOCK]
    out_base = Out + (n * H + h) * W + w0
    tl.store(out_base + offs_w, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        n, c, h, w = shape
        out = torch.empty((n, 1, h, w), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (n * h * (w // BLOCK),)
        _relu_gelu_max_kernel[grid](x, out, n, h, w, C=c, BLOCK=BLOCK)
        return out
