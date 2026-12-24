import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, Out, clip_value,
                       M, N, d0, d1,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * N

    x = tl.load(X + offs, mask=mask)
    xc = tl.clamp(x, -clip_value, clip_value)

    # linear index over x (row-major, shape (M, N))
    i = offs // N
    j = offs % N
    idx = i * d0 + j * d1
    tl.store(Out + idx, xc, mask=mask)
    tl.store(Out + M * N + idx, xc, mask=mask)
    tl.store(Out + 2 * M * N + idx, xc, mask=mask)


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
        Mrows = M // N

        # strides of the original x (row-major)
        if ndim >= 1:
            sN = 1
            sM = shape[-2] * sN if ndim >= 2 else 0
        else:
            sM = 0
            sN = 0

        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        # out_flat is a contiguous view with shape (3, M)
        # out_flat[k] is the k-th stack copy
        # The flat offset for stack k, row i, col j is: k * M * N + i * d0 + j * d1
        out_flat = out.view(-1)  # fully flat contiguous tensor
        base = out_flat  # pointer to start of the 3*M*N contiguous buffer
        d0 = sM
        d1 = sN

        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _clip_stack_kernel[grid](
            x, base, self.clip_value,
            M, N, d0, d1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
