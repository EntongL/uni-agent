import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(
    x_ptr, out_ptr,
    B, H, W, N,
    BLOCK_SIZE: tl.constexpr,
):
    # x : (B, H, W) contiguous
    # out : (N, N, B, H, W) contiguous with
    #   out[n0][n1][b][h][w] = Hardswish(x[b][h][w])
    # independent of the two stack indices, so every element of x maps to
    # N*N copies.
    #
    # flat input index e = b*(H*W) + h*W + w  ->  b*HW + r  (r = h*W + w)
    # flat output index for [n0][n1][b][h][w] = ((n0*N + n1)*B + b)*HW + r
    # For fixed (b, r) the N*N copies sit in blocks separated by B*HW.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < B * H * W
    xv = tl.load(x_ptr + offs, mask=mask)
    # Hardswish: x * clamp(x + 0.5, 0, 3) / 6
    hs = xv * tl.minimum(tl.maximum(xv + 0.5, 0.0), 3.0) / 6.0

    b = offs // (H * W)
    r = offs % (H * W)
    base = b * (H * W) + r
    step = B * H * W
    for k in tl.range(0, N * N):
        tl.store(out_ptr + base + k * step, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        N = self.input_dim
        out = torch.empty((N, N, B, H, W), dtype=x.dtype, device=x.device)
        total = B * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](
            x, out, B, H, W, N, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
