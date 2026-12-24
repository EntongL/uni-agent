import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, B, C, D, E, D_E, OUT_TOTAL):
    # X: [B, C, D, E] contiguous.  Out: [B, 1, D, E]
    # out[b,0,d,e] = max over c in [0,C) of gelu(relu(x[b,c,d,e]))
    # A fixed grid of 256 programs is launched; each program strides the
    # OUT_TOTAL output elements by tl.num_programs(0), covering the whole
    # tensor for any size while staying well under the 65535-program limit.
    p = tl.program_id(0)
    for idx in range(p, OUT_TOTAL, tl.num_programs(0)):
        b = idx // D_E
        r = idx - b * D_E
        d = r // E
        e = r - d * E
        base = ((b * C) * D + d) * E + e
        acc = 0.0
        for c in tl.range(0, C):
            v = tl.load(X + base + c * D * E)
            g = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
            acc = tl.maximum(acc, tl.where(v > 0.0, g, 0.0))
        tl.store(Out + idx, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, D, E = x.shape
        out = torch.empty((B, 1, D, E), dtype=x.dtype, device=x.device)
        D_E = D * E
        out_total = B * D * E
        grid = (256,)
        _relu_gelu_max_kernel[grid](x, out, B, C, D, E, D_E, out_total)
        return out
