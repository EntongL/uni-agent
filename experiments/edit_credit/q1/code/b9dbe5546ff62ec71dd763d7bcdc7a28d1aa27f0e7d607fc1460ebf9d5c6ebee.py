import torch
import triton
import triton.language as tl


@triton.jit
def _tfmod(a, b):
    # torch/C fmod semantics: a - b * trunc(a / b), trunc toward zero, result sign = sign(a).
    q = a / b
    fq = tl.floor(q)
    neg_nonint = (q < 0) & (fq != q)
    trunc_q = tl.where(neg_nonint, fq + 1.0, fq)
    return a - b * trunc_q


@triton.jit
def _fmod_roll_vec_kernel(x_ptr, o_ptr, divisor_f,
                          R, C, s0, s1,
                          RPR, BLK: tl.constexpr):
    pid = tl.program_id(0)
    r_out = pid // RPR
    col_block = pid % RPR
    c0 = col_block * BLK

    offs = tl.arange(0, BLK)
    col_out = c0 + offs
    mask = col_out < C
    # torch.roll: out[i,j] = base[(i - s0) mod R, (j - s1) mod C]; base already fmod'd source values
    row_in = (r_out - s0) % R
    col_in = (col_out - s1) % C

    idx = row_in * C + col_in
    val = tl.load(x_ptr + idx, mask=mask)
    res = _tfmod(val, divisor_f)
    oidx = r_out * C + col_out
    tl.store(o_ptr + oidx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        divisor = self.divisor
        shifts = self.shifts
        if torch.is_tensor(divisor):
            div_f = float(divisor.detach().reshape(-1)[0].item())
        else:
            div_f = float(divisor)

        s0 = int(shifts[0]) if len(shifts) > 0 else 0
        s1 = int(shifts[1]) if len(shifts) > 1 else 0

        orig_shape = x.shape
        if x.dim() == 2:
            x2 = x.contiguous()
        else:
            x2 = x.reshape(x.size(0), -1).contiguous()
        R = x2.size(0)
        C = x2.size(1)
        out2 = torch.empty_like(x2)

        if C <= 1024:
            BLK = max(1, triton.next_power_of_2(C))
            _fmod_roll_vec_kernel[(R,)](
                x2, out2, div_f,
                R, C, s0, s1,
                RPR=1, BLK=BLK,
            )
        else:
            BLK = 128
            RPR = triton.cdiv(C, BLK)
            _fmod_roll_vec_kernel[(R * RPR,)](
                x2, out2, div_f,
                R, C, s0, s1,
                RPR=RPR, BLK=BLK,
            )

        if x.dim() != 2:
            return out2.reshape(orig_shape)
        return out2
