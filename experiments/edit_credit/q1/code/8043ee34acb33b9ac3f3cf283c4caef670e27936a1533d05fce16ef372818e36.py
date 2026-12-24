import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, N, C, M, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // M
    m = pid % M
    offs_c = tl.arange(0, C)
    # load [C, BLOCK] tile across M dim for this (n, m)
    base = X + (n * C + 0) * M + m * BLOCK
    vals = tl.load(base + offs_c[:, None] * M + tl.arange(0, BLOCK)[None, :])
    vals = tl.maximum(vals, 0.0)  # relu
    # gelu (tanh approximation)
    inner = 0.7978845608028654 * (vals + 0.044715 * vals * vals * vals)
    gelu = 0.5 * vals * (1.0 + tl.math.tanh(inner))
    result = tl.max(gelu, axis=0)  # [BLOCK]
    out_base = Out + (n * C + 0) * M + m * BLOCK
    tl.store(out_base + tl.arange(0, BLOCK), result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        out = torch.empty((shape[0], 1, shape[2], shape[3]), dtype=x.dtype, device=x.device)
        n = shape[0]
        c = shape[1]
        m = shape[3]
        BLOCK = 128
        grid = (n * (m // BLOCK),)
        _relu_gelu_max_kernel[grid](x, out, n, c, m, BLOCK=BLOCK)
        return out
