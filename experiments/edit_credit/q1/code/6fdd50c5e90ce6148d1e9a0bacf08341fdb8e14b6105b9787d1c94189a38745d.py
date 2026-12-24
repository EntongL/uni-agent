import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, D, E, B):
    # X: [B, C, D, E] contiguous.  Out: [B, 1, D, E]
    # out[b,0,d,e] = max over c in [0,C) of gelu(relu(x[b,c,d,e]))
    # relu(x) = x if x > 0 else 0 ; gelu(relu(x)) = 0 when x <= 0,
    # otherwise 0.5*x*(1+erf(x/sqrt(2))).  Full (E, D, B) grid.
    e = tl.program_id(0)
    d = tl.program_id(1)
    b = tl.program_id(2)
    base = (((b * C) * D + d) * E + e)
    acc = 0.0
    for c in tl.range(0, C):
        v = tl.load(X + base + c * D * E)
        g = 0.5 * v * (1.0 + tl.math.erf((v * 0.7071067811865476).to(tl.float64))).to(tl.float32)
        acc = tl.maximum(acc, tl.where(v > 0.0, g, 0.0))
    tl.store(Out + (b * D + d) * E + e, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, D, E = x.shape
        out = torch.empty((B, 1, D, E), dtype=x.dtype, device=x.device)
        grid = (E, D, B)
        _relu_gelu_max_kernel[grid](x, out, C, D, E, B)
        return out
