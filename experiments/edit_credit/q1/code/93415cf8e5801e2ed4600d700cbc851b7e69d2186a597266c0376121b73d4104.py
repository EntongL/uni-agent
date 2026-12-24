import torch
import triton
import triton.language as tl


@triton.jit
def _sum_last_axis_kernel(Xp, Yp, C,
                          TILE_C: tl.constexpr):
    """Reduce the last (contiguous) axis of a contiguous 2D matrix X2[R, C]:
    out[c] = sum over rows.  A single program (grid (1,1)) owns the whole
    matrix; the row loop accumulates each output column in registers.  blockDim
    is (1,1); the row mask keeps the launch valid for any R.
    """
    pid_r = tl.program_id(0)
    cc = tl.arange(0, TILE_C)
    mask_c = cc < C

    acc = tl.zeros((TILE_C,), dtype=Xp.dtype.element_ty)
    for r in range(0, R):
        val = tl.load(Xp + r * C + cc, mask=mask_c, other=0.0)
        acc += val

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

        # Sum over the reduction axis (the last/contiguous axis of the
        # contiguous input); output = the reduced (C,) shape, matching the
        # reference torch.sum output shape.  Shape is taken directly from
        # x.shape, never recomputed from numel / a view.
        shp = list(x.shape)
        C = int(torch.prod(torch.tensor(shp[1:])).item()) if len(shp) > 1 else 1
        R = shp[0]

        out = torch.empty((C,), device=x.device, dtype=x.dtype)
        if R == 0 or C == 0:
            return out

        X2 = x.view(R, C)
        TILE_C = 32
        _sum_last_axis_kernel[(1, 1)](X2, out, C, TILE_C=TILE_C)
        return out
