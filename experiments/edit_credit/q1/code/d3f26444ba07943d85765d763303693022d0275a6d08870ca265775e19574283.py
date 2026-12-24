import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tmm_kernel(x_ptr, p_ptr, out_ptr, dim0, dim1, B, T, R, N, M, O,
                TB: tl.constexpr, TS: tl.constexpr, TC: tl.constexpr,
                LOOP_T: tl.constexpr, LOOP_R: tl.constexpr, LOOP_C: tl.constexpr):
    pb = tl.program_id(0)
    ptn = tl.program_id(1)
    ptm = tl.program_id(2)
    b0 = pb * TB
    n0 = ptn * TS
    m0 = ptm * TC
    for bt in range(0, LOOP_T):
        for br in range(0, LOOP_R):
            for bc in range(0, LOOP_C):
                t = bt * TS + n0
                r = br * TC + m0
                c = bc * TC
                t_ok = t < N
                r_ok = r < M
                c_ok = c < O
                if (t_ok and r_ok and c_ok):
                    tvec = tl.arange(0, TS)
                    rvec = tl.arange(0, TC)
                    cvec = tl.arange(0, TC)
                    tmask = tvec < N
                    cmask = cvec < O
                    src = tl.load(x_ptr + (t * R + r) * O + cvec,
                                  mask=cmask, other=0.)
                    mtr = tl.load(p_ptr + (b0 + rvec) * O + t,
                                  mask=rvec < M, other=0.)
                    mtc = tl.load(p_ptr + (b0 + tvec) * O + r,
                                  mask=tmask, other=0.)
                    tl.store(out_ptr + (t * M + r) * O + cvec,
                             src * mtr * mtc, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        x = x.contiguous()
        m = self.multiply_tensor.contiguous()
        o = x.shape[0]
        n = x.shape[1]
        mm = x.shape[2]
        r = mm
        t = o
        d0 = int(self.dim0)
        d1 = int(self.dim1)
        B = n
        TB = 1
        TS = triton.next_power_of_2(t)
        TC = triton.next_power_of_2(o)
        T = t // TS
        R = r // TC
        C = o // TC
        LOOP_T = 1
        LOOP_R = 1
        LOOP_C = 1
        while (LOOP_T < T and LOOP_R < R and LOOP_C < C and
               LOOP_T * LOOP_R * LOOP_C <= 4):
            LOOP_T *= 2
            LOOP_R *= 2
            LOOP_C *= 2
        while (LOOP_T < T and LOOP_R < R and LOOP_C < C and
               LOOP_T * LOOP_R * LOOP_C <= 16):
            LOOP_C *= 2
        grid = (B // TB, T, R)
        _tmm_kernel[grid](x, m, x, d0, d1, B, T, R, N=t, M=r, O=o,
                          TB=TB, TS=TS, TC=TC,
                          LOOP_T=LOOP_T, LOOP_R=LOOP_R, LOOP_C=LOOP_C)
        return x
