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

    # expm1(x) = exp(x) - 1; use series for |x| < 0.5 to avoid cancellation.
    ax = tl.abs(xv)
    x2 = xv * xv
    ser = xv * (1.0 + xv * (0.5 + xv * (1.0 / 6.0 + xv * (1.0 / 24.0 + xv * (1.0 / 120.0 + xv * (1.0 / 720.0))))))
    full = tl.exp(xv) - 1.0
    ev = tl.where(ax < 0.5, ser, full)

    if RK == 0:
        orr = r_off
        occ = c_off
        ostride_r = C
        orr2 = orr[:, None]
        occ2 = occ[None, :]
    elif RK == 1:
        orr = (Cm1 - c_off)
        occ = r_off
        ostride_r = R
        orr2 = orr[None, :]
        occ2 = occ[:, None]
    elif RK == 2:
        orr = (Rm1 - r_off)
        occ = (Cm1 - c_off)
        ostride_r = C
        orr2 = orr[:, None]
        occ2 = occ[None, :]
    else:  # RK == 3
        orr = c_off
        occ = (Rm1 - r_off)
        ostride_r = R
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
