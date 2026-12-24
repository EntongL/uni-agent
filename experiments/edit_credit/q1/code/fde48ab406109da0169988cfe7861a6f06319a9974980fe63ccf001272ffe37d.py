import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_tan_kernel(xp_ptr, out_ptr, N, R, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    mask = offs < N
    row = offs // R
    v = tl.load(xp_ptr + row, mask=mask)
    r = tl.sin(v) / tl.cos(v)
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        ndim = x.dim()
        dim = self.repeat_interleave_dim
        if dim < 0:
            dim = ndim + dim
        shape = list(x.shape)
        R = shape[dim]
        r = self.repeat_interleave_values

        # Move `dim` to the front, keeping other dims in their original order.
        perm = [dim] + [i for i in range(ndim) if i != dim]
        xp = x.permute(perm).contiguous()

        N = R * r * xp.numel() // R  # total output elements

        out = torch.empty(N, device=x.device, dtype=x.dtype)
        TILE = 256
        grid = (triton.cdiv(N, TILE),)
        _rep_tan_kernel[grid](xp, out, N, r, TILE=TILE)

        # out is flat in permuted (leading dim) order: (R*r, then other dims).
        perm_shape = [R * r] + [shape[i] for i in perm[1:]]
        out = out.reshape(perm_shape)

        # inverse permutation: new axis 0 -> dim; remaining perm axes in order
        inv_perm = [0] * ndim
        inv_perm[dim] = 0
        k = 1
        for i in range(ndim):
            if i != dim:
                inv_perm[i] = k
                k += 1
        out = out.permute(*inv_perm)

        new_shape = list(shape)
        new_shape[dim] = R * r
        return out.reshape(new_shape)
