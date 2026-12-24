import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_hardswish_kernel(
    X, Y,
    B, H, W,
    n_elem,
    BLOCK_SIZE: tl.constexpr,
):
    # Compute out[a, i, j, k] = hardswish(x[i, j, k])  (a-independent broadcast).
    # Y is the flattened [B, H, W] view of the source tensor x.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(Y + offs, mask=mask)
    # Hardswish: x * clamp(x + 3, 0, 6) / 6
    v = x * tl.clamp(x + 3.0, 0.0, 6.0) / 6.0
    # Write to all A = input_dim planes (out shape [A, B, H, W]).
    for a in tl.static_range(2):
        tl.store(Y + a * n_elem + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        A = self.input_dim
        x = x.contiguous()
        B, H, W = x.shape
        n_elem = B * H * W
        out = torch.empty((A, A, B, H, W), dtype=x.dtype, device=x.device)
        # Use a fixed grid of 256 programs and loop tiles with tl.num_programs(0).
        grid = (256,)
        BLOCK_SIZE = triton.next_power_of_2(max(1, (n_elem + grid[0] - 1) // grid[0]))
        _stack_hardswish_kernel[grid](
            x, out, B, H, W, n_elem,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
