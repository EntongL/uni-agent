import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_rir_r1d_rpt_const_rin_int_cint_int(
    X, Y,
    R_IN,
    C_IN,
    RPT: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    om = pid_m * BR + tl.arange(0, BR)
    on = pid_n * BC + tl.arange(0, BC)
    R_OUT: tl.constexpr = RPT * BR
    m_ok = om < R_OUT
    n_ok = on < C_IN
    src_r = om // RPT
    rm = (src_r < R_IN) & m_ok
    xmask = rm[:, None] & n_ok[None, :]
    v = tl.load(X + src_r[:, None] * C_IN + on[None, :], mask=xmask, other=0.0)
    v = tl.maximum(v, 0.0)
    smask = m_ok[:, None] & n_ok[None, :]
    tl.store(Y + om[:, None] * C_IN + on[None, :], v, mask=smask)


def _kfn_rir_r1d_rpt_const_rin_int_cint_int(x2d, y2d, r_in_i, c_in_i, rpt_c, br_c, bc_c):
    _k_rir_r1d_rpt_const_rin_int_cint_int[(br_c, bc_c)](x2d, y2d, r_in_i, c_in_i, rpt_c, br_c, bc_c)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = int(repeat_times)

    def forward(self, x):
        x = x.contiguous()
        R_IN, C_IN = int(x.shape[0]), int(x.shape[1])
        rpt = self.repeat_times
        R_OUT = R_IN * rpt
        y = torch.empty((R_OUT, C_IN), device=x.device, dtype=x.dtype)
        RCT = 8
        BC = C_IN if (C_IN <= 512 and (C_IN & (C_IN - 1)) == 0) else 512
        BR = (R_OUT + RCT - 1) // RCT
        while (BR & (BR - 1)) or (BR < RCT):
            BR += 1
        BCp2 = 1
        while BCp2 < BC:
            BCp2 <<= 1
        if BR * BCp2 > 1024:
            BR = RCT
            while (BR & (BR - 1)) or (BR < RCT):
                BR += 1
        _kfn_rir_r1d_rpt_const_rin_int_cint_int(x, y, R_IN, C_IN, rpt, BR, BCp2)
        return y
