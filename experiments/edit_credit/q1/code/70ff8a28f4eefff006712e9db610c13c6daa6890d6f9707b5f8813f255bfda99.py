import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(Xp, Yp, R, C,
                     TILE_R: tl.constexpr, TILE_C: tl.constexpr):
    """out2[0, c] = sum over the reduction axis R of X2[i, c].

    The leading axis (R) is the reduction axis; the trailing axis (C) is the
    output axis.  One program block per (row-tile, col-tile); accumulate over
    the reduction axis in registers and write the single result row.
    """
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r0 = pid_r * TILE_R
    cc = pid_c * TILE_C + tl.arange(0, TILE_C)

    mask_c = cc < C
    acc = tl.zeros((TILE_C,), dtype=Xp.dtype.element_ty)

    for rr in range(r0, min(r0 + TILE_R, R)):
        val = tl.load(Xp + rr * C + cc, mask=mask_c, other=0.0)
        acc += val

    # Output row index 0 (the reduction axis keeps size 1).
    tl.store(Yp + cc, acc, mask=mask_c)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()

        if nd == 0:
            return x.clone()

        # torch.sum(x, dim=self.dim): reduce along self.dim, keep size 1.
        # Fold all axes before the reduction axis into the reduction axis (R),
        # all axes after it into the output axis (C).  The reduction axis is the
        # leading one, so its elements are contiguous in memory (row-major) and
        # each output element is a strided column load.
        rd = self.dim
        pre = list(x.shape[:rd])
        post = list(x.shape[rd + 1:])
        R = int(torch.prod(torch.tensor(pre)).item()) if pre else 1
        C = int(torch.prod(torch.tensor(post)).item()) if post else 1

        # torch.sum keeps the reduced dim with size 1 (never drops it).
        out_shape = list(x.shape)
        out_shape[rd] = 1
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        if R == 0 or C == 0:
            return out

        X2 = x.view(R, C)
        out2 = out.view(1, C)

        TILE_C = 32
        TILE_R = 32
        grid = (triton.cdiv(R, TILE_R), triton.cdiv(C, TILE_C))
        _sum_dim0_kernel[grid](X2, out2, R, C,
                               TILE_R=TILE_R, TILE_C=TILE_C)
        return out
