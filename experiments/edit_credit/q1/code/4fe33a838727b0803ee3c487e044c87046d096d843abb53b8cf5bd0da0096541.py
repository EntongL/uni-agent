import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, D, E, BLOCK_D: tl.constexpr):
    # X: [B, C, D, E] contiguous.  Out: [B, 1, D, E]
    # Each program handles one (b, e) and a slice of the D axis.
    e = tl.program_id(0)
    b = tl.program_id(1)
    d_lo = tl.program_id(2) * tl.num_programs(2)
    for d in range(d_lo, D, tl.num_programs(2)):
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        result = tl.full([BLOCK_D], float('-inf'), dtype=tl.float32)
        for c in tl.range(0, C):
            x = tl.load(X + (((b * C + c) * D + d) * E + e) * 1 + offs,
                        mask=mask, other=float('-inf'))
            x = tl.maximum(x, 0.0)  # relu
            gelu = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
            result = tl.maximum(result, gelu)
        tl.store(Out + ((b * D + d) * E + e) * 1 + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, D, E = x.shape
        out = torch.empty((B, 1, D, E), dtype=x.dtype, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        grid = (E, B, 1)
        _relu_gelu_max_kernel[grid](x, out, C, D, E, BLOCK_D=BLOCK_D)
        return out
