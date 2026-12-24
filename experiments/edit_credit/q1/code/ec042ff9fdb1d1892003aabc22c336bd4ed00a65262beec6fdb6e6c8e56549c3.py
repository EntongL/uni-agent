import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_hardswish_stack_kernel(
    X,
    OUT,
    N_IN,
    D,
    K,
    IN_STRIDE,
    OUT_STRIDE,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    mask = offs < N_IN
    mask = mask & (tl.arange(0, TILE) < TILE)

    x = tl.load(X + offs, mask=mask, other=0.0)

    # Hardswish: x * relu6(x + 3) / 6
    h = x * tl.maximum(tl.minimum(x + 3.0, 6.0), 0.0) / 6.0

    for i in tl.static_range(D):
        for k in tl.static_range(K):
            dst = (i * K + k) * N_IN + offs
            tl.store(OUT + dst, h, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N_IN = x.numel()
        D = self.input_dim
        K = self.input_dim

        out = torch.empty(
            (D, D) + tuple(x.shape), dtype=x.dtype, device=x.device
        )

        TILE = 256
        grid = (triton.cdiv(N_IN, TILE),)
        _stack_hardswish_stack_kernel[grid](
            x,
            out,
            N_IN,
            D,
            K,
            x.stride()[0] if x.dim() else 1,
            out.stride()[0],
            TILE,
        )
        return out
