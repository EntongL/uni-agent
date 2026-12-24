import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, N, TILES_PER: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = C * N
    stride = TILES_PER * BLOCK
    acc = tl.full((BLOCK,), float('-inf'), dtype=tl.float32)
    for off in range(0, total, stride):
        g = off + pid * BLOCK
        b = g // N
        n = g - b * N
        for c in range(C):
            x = tl.load(X + (b * C + c) * N + n + tl.arange(0, BLOCK)).to(tl.float32)
            x = tl.maximum(x, 0.0)
            y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
            acc = tl.maximum(acc, y)
    tl.store(Out + b * N + n + tl.arange(0, BLOCK), acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        N = H * W
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)
        BLOCK = 128
        TILES_PER = (N // BLOCK) * B
        _relu_gelu_max_kernel[(256,)](x, out, C, N, TILES_PER=TILES_PER, BLOCK=BLOCK)
        return out
