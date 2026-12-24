import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, D, E):
    # X: [B, C, D, E] contiguous.  Out: [B, 1, D, E]
    # out[b,0,d,e] = max over c in [0,C) of gelu(relu(x[b,c,d,e]))
    e = tl.program_id(0)
    d = tl.program_id(1)
    b = tl.program_id(2)
    acc = float('-inf')
    for c in tl.range(0, C):
        v = tl.load(X + (((b * C + c) * D + d) * E + e))
        v = tl.maximum(v, 0.0)  # relu
        g = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))  # gelu
        acc = tl.maximum(acc, g)
    tl.store(Out + (b * D + d) * E + e, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, D, E = x.shape
        out = torch.empty((B, 1, D, E), dtype=x.dtype, device=x.device)
        grid = (E, D, B)
        _relu_gelu_max_kernel[grid](x, out, C, D, E)
        return out
