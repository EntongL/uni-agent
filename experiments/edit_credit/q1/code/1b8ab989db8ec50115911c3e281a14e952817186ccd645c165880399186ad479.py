import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(Xp, Yp, R, C,
                     TILE_R: tl.constexpr, TILE_C: tl.constexpr):
    """Reduce over the leading axis (R): out2[0, c] = sum_i X2[i, c].

    R = size of the reduction axis (folded leading axes), C = size of the
    output axis (folded trailing axes).  Reduction elements are contiguous in
    row-major memory (stride 1); each output element is a strided column load
    (stride C).  One program per (row-tile, col-tile); accumulate the reduction
    axis in registers and write the single result row (row index 0).
    """
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r0 = pid_r * TILE_R
    cc = pid_c * TILE_C + tl.arange(0, TILE_C)
    mask_c = cc < C

    acc = tl.zeros((TILE_C,), dtype=Xp.dtype.element_ty)
    for rr in tl.range(r0, r0 + TILE_R):
        if rr < R:
            acc += tl.load(Xp + rr * C + cc, mask=mask_c, other=0.0)

    # out2 has shape (1, C); row index 0 is contiguous.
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

        # Sum over the reduction axis given by self.dim; fold the leading axes
        # into R (reduction) and the trailing axes into C (output).
        rd = self.dim
        pre = list(x.shape[:rd])
        post = list(x.shape[rd + 1:])
        R = int(torch.prod(torch.tensor(pre)).item()) if pre else 1
        C = int(torch.prod(torch.tensor(post)).item()) if post else 1

        # Allocate the reduction output directly (row-major), shape (1, C).
        out2 = torch.empty((1, C), device=x.device, dtype=x.dtype)

        if R == 0 or C == 0:
            return out2

        X2 = x.view(R, C)

        TILE_R = 32
        TILE_C = 32
        grid = (triton.cdiv(R, TILE_R), triton.cdiv(C, TILE_C))
        _sum_dim0_kernel[grid](X2, out2, R, C,
                               TILE_R=TILE_R, TILE_C=TILE_C)
        return out2
