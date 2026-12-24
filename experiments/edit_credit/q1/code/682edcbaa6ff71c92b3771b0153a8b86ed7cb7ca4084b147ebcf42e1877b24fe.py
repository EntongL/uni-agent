import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, B, C, H, W, BLOCK: tl.constexpr):
    # X: [B, C, H, W]; Out: [B, 1, H, W]
    # out[b,0,h,w] = max_c gelu(relu(x[b,c,h,w]))
    total = B * H * W
    num = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for idx in range(pid0 * BLOCK, total, num * BLOCK):
        flat = idx
        w = flat % W
        hw = flat // W
        h = hw % H
        b = hw // H
        acc = float('-inf')
        for c in range(C):
            x = tl.load(X + ((b * C + c) * H + h) * W + w)
            x = tl.maximum(x, 0.0)  # relu
            # gelu (tanh approximation)
            inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
            g = 0.5 * x * (1.0 + tl.math.tanh(inner))
            acc = tl.maximum(acc, g)
        tl.store(Out + (b * H + h) * W + w, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        grid = (256,)
        _relu_gelu_max_kernel[grid](x, out, B, C, H, W, BLOCK=1)
        return out
