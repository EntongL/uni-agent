import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_rot90_kernel(X, Y,
                        R, C,
                        Rm1, Cm1,  # R-1, C-1
                        RK,        # k mod 4 (0..3)
                        BLOCK_R: tl.constexpr,
                        BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r_off = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    r_mask = r_off < R
    c_mask = c_off < C
    mask2d = r_mask[:, None] & c_mask[None, :]

    xptr = X + r_off[:, None] * C + c_off[None, :]
    xv = tl.load(xptr, mask=mask2d, other=0.0)
    ev = tl.math.expm1(xv)

    # Determine output coordinates for each (r, c) input element based on RK.
    # Output stored via pointer arithmetic into Y which has appropriate shape/stride.
    # We handle each RK branch separately with its own out-shape strides.

    if RK == 0:
        # out[r, c], shape (R, C), row stride C
        orr = r_off
        occ = c_off
        ostride_r = C
        ostride_c = 1
        omask_r = r_mask
        omask_c = c_mask
    elif RK == 1:
        # out[C-1-c, r], shape (C, R), row stride R
        orr = (Cm1 - c_off)  # first dim index
        occ = r_off          # second dim index
        ostride_r = R        # stride for first(out) dim
        ostride_c = 1
        # element at out[i, j] address = i*R + j ; here i=orr, j=occ
        omask_r = c_mask     # orr derived from c
        omask_c = r_mask
    elif RK == 2:
        # out[R-1-r, C-1-c], shape (R, C), row stride C
        orr = (Rm1 - r_off)
        occ = (Cm1 - c_off)
        ostride_r = C
        ostride_c = 1
        omask_r = r_mask
        omask_c = c_mask
    else:  # RK == 3
        # out[c, R-1-r], shape (C, R), row stride R
        orr = c_off
        occ = (Rm1 - r_off)
        ostride_r = R
        ostride_c = 1
        omask_r = c_mask
        omask_c = r_mask

    # Build output address. For RK 0/2 out shape (R,C): addr = orr*ostride_r + occ
    # For RK 1/3 out shape (C,R): addr = orr*R + occ  (ostride_r=R already)
    # orr is a vector over one axis, occ over the other. Need outer combination.
    # We'll reconstruct 2D by treating orr as row-like and occ as col-like but they
    # may map to different original axes. Compute addr = orr_expand * ostride_r + occ_expand.

    if RK == 0:
        orr2 = orr[:, None]
        occ2 = occ[None, :]
    elif RK == 1:
        # orr from c (col axis), occ from r (row axis)
        orr2 = orr[None, :]
        occ2 = occ[:, None]
    elif RK == 2:
        orr2 = orr[:, None]
        occ2 = occ[None, :]
    else:
        orr2 = orr[None, :]
        occ2 = occ[:, None]

    oaddr = orr2 * ostride_r + occ2
    yptr = Y + oaddr
    tl.store(yptr, ev, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, rotation_dims, rotation_k):
        super().__init__()
        self.input_dim = input_dim
        self.rotation_dims = tuple(rotation_dims)
        self.rotation_k = int(rotation_k)

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        rk = ((self.rotation_k % 4) + 4) % 4
        if rk in (1, 3):
            oR, oC = C, R
        else:
            oR, oC = R, C
        y = torch.empty((oR, oC), device=x.device, dtype=x.dtype)

        BLOCK_R = 16
        BLOCK_C = 16
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _expm1_rot90_kernel[grid](
            x, y,
            R, C,
            R - 1, C - 1,
            rk,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return y
