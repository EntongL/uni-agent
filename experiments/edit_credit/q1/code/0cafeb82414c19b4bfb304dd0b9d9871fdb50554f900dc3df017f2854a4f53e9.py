import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, D, E, B):
    # X: [B, C, D, E] contiguous.  Out: [B, 1, D, E]
    # out[b,0,d,e] = max over c in [0,C) of gelu(relu(x[b,c,d,e]))
    # gelu(relu(x)) = 0 for x<=0, else 0.5*x*(1+erf(x/sqrt(2))).
    # Because relu(x)=max(x,0) is nondecreasing and gelu is nondecreasing
    # on [0,inf), gelu(relu(x)) is nondecreasing in x.  Hence
    #   max_c gelu(relu(x_c)) = gelu(relu(max_c x_c)).
    # This computes m = max_c x_c, then applies the same elementwise
    # gelu(relu(.)) on the single scalar m, avoiding per-channel erf.
    e = tl.program_id(0)
    d = tl.program_id(1)
    b = tl.program_id(2)
    base = (((b * C) * D + d) * E + e)
    m = tl.minimum(tl.load(X + base), 0.0)
    for c in tl.range(1, C):
        m = tl.maximum(m, tl.load(X + base + c * D * E))
    g = 0.5 * m * (1.0 + tl.math.erf(m * 0.7071067811865476))
    tl.store(Out + (b * D + d) * E + e, g)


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
