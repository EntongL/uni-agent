import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused elementwise:  y = Hardswish(GELU(x))
#   nn.GELU() default is the exact form: 0.5 * x * (1 + erf(x / sqrt(2)))
#   nn.Hardswish():                       x * relu6(x + 3) / 6
# sqrt(0.5) folded as a fp64-derived fp32 literal (no host-global closure).


@triton.jit
def _gelu_hardswish_flat_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    # Each program owns a disjoint contiguous tile of the flattened buffer.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask, other=0.0)

    # --- GELU (exact) ---
    gelu_x = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))

    # --- Hardswish ---
    relu6 = tl.minimum(tl.maximum(gelu_x + 3.0, 0.0), 6.0)
    hs = gelu_x * relu6 * (1.0 / 6.0)

    tl.store(Y + offsets, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        y = torch.empty_like(x_in)
        n_elements = x_in.numel()

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_hardswish_flat_kernel[grid](x_in, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
