import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_3d_kernel(
    X_ptr, OUT_ptr,
    D0, D1, D2,
    xs0, xs1, xs2,
    os0, os1, os2,
    cond_val,
    s0, s1,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = D0 * D1 * D2
    mask = offs < total

    # decompose linear index into (b, h, w) over [D0, D1, D2] (integer div/mod)
    hw = offs // D2
    w = offs - hw * D2
    h = hw // D1
    b = hw - h * D1

    # torch.roll(x, shifts=(s0, s1), dims=(0, 1)) with small positive shifts:
    #   out[b, h, w] = x[(b + s0) % D0, (h + s1) % D1, w]
    # Compute the wrap-around WITHOUT the scalar '%' operator (BiSheng miscompiles
    # scalar remainder into a broadcast/uniform-buffer overflow). For s in (0, D):
    #   (d + s) % D == d + s  if d + s < D  else  d + s - D
    bs = b + s0
    sb = tl.where(bs < D0, bs, bs - D0)
    hs = h + s1
    sh = tl.where(hs < D1, hs, hs - D1)

    x = tl.load(X_ptr + sb * xs0 + sh * xs1 + w * xs2, mask=mask)
    y = tl.maximum(x, cond_val)  # torch.where(x > cond, x, cond)
    tl.store(OUT_ptr + b * os0 + h * os1 + w * os2, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        D0, D1, D2 = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty((D0, D1, D2), dtype=x.dtype, device=x.device)
        cond_val = float(self.condition_tensor)
        s0 = self.shift[0]
        s1 = self.shift[1]
        BLOCK_SIZE = 128
        grid = (triton.cdiv(D0 * D1 * D2, BLOCK_SIZE),)
        _where_roll_3d_kernel[grid](
            x, out,
            D0, D1, D2,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            cond_val,
            s0, s1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
