import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, D, E, BLOCK_D: tl.constexpr):
    # X: [B, C, D, E] contiguous.  Out: [B, 1, D, E]
    pid = tl.program_id(0)
    b = pid // (D * E)
    rem = pid % (D * E)
    d = rem // E
    e = rem % E
    base = X + ((b * C + d) * E + e) * D
    # reduce over C channels; each channel contributes a vector over D
    result = tl.full([BLOCK_D], float('-inf'), dtype=tl.float32)
    for c in tl.range(0, C):
        offs = tl.arange(0, BLOCK_D)
        x = tl.load(base + c * E * D + offs, mask=offs < D, other=float('-inf'))
        x = tl.maximum(x, 0.0)  # relu
        gelu = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        result = tl.maximum(result, gelu)
    offs = tl.arange(0, BLOCK_D)
    tl.store(Out + ((b * D + d) * E + e) * 1 + offs, result, mask=offs < D)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, D, E = x.shape
        out = torch.empty((B, 1, D, E), dtype=x.dtype, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        grid = (B * D * E,)
        _relu_gelu_max_kernel[grid](x, out, C, D, E, BLOCK_D=BLOCK_D)
        return out
