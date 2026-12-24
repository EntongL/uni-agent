import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_kernel(X, Out, clip_value,
                 M, N,
                 BLOCK_SIZE: tl.constexpr):
    # Each program handles one tile of M*N elements
    # Out has shape (3, M, N) in row-major; we write all 3 copies
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * N

    x = tl.load(X + offs, mask=mask)
    xc = tl.clamp(x, -clip_value, clip_value)

    # Row and col in the 2D input
    row = offs // N
    col = offs - row * N
    # Flat offset in (M, N) tile
    flat_idx = row * N + col  # same as offs, but explicit

    # Write to 3 copies in Out (shape 3*M*N, contiguous)
    tl.store(Out + flat_idx, xc, mask=mask)
    tl.store(Out + M * N + flat_idx, xc, mask=mask)
    tl.store(Out + 2 * M * N + flat_idx, xc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        ndim = x.dim()

        if ndim == 0:
            out_shape = [3] + shape
        elif self.stack_dimension == 0:
            out_shape = [3] + shape
        else:
            out_shape = shape[:self.stack_dimension] + [3] + shape[self.stack_dimension:]

        M = x.numel()
        N = shape[-1] if ndim >= 1 else 1

        # Allocate contiguous flat buffer of size 3*M (== 3*M*N since M = M*N for 2D)
        out_flat = torch.empty(3 * M, device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = ((M + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _clip_kernel[grid](
            x, out_flat, float(self.clip_value),
            M, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out_flat.view(out_shape)
