import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, OUT,
                       clip_value,
                       N0, N1,
                       dim,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N1

    x = tl.load(X + offs, mask=mask)
    x = tl.clamp(x, -clip_value, clip_value)

    out = tl.zeros((BLOCK_SIZE,), dtype=OUT.dtype.element_ty)
    if dim == 0:
        for c in tl.static_range(3):
            out += tl.where((offs % N1) == c * N1, x, 0.0)
    else:
        for c in tl.static_range(3):
            out += tl.where((offs // N1) == c, x, 0.0)

    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        clip_value = float(self.clip_value)
        dim = int(self.stack_dimension)

        if x.dim() == 0:
            x = x.unsqueeze(0)

        ndim = x.dim()
        if dim >= ndim:
            dim = ndim
        if dim < 0:
            dim = ndim + dim

        shape = list(x.shape)
        out_shape = shape[:dim] + [3] + shape[dim:]

        x = x.contiguous()
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        N0 = out.numel() // 3
        N1 = N0 * 3
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N1, BLOCK_SIZE),)

        _clip_stack_kernel[grid](
            x, out, clip_value,
            N0, N1, dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
