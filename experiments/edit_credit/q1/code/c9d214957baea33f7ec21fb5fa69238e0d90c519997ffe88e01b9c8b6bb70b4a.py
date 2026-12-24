import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_small_kernel(x_ptr, o_ptr, divisor_f,
                            R, C, s0, s1):
    base = tl.program_id(0)
    row_out = base // C
    col_out = base % C
    # torch.roll semantics: out[i,j] = fmod(in[(i-s0) mod R, (j-s1) mod C])
    row_in = (row_out - s0) % R
    col_in = (col_out - s1) % C
    idx = row_in * C + col_in
    val = tl.load(x_ptr + idx)
    res = tl.math.fmod(val, divisor_f)
    tl.store(o_ptr + base, res)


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
    row_in = (r_out - s0) % R
    col_in = (col_out - s1) % C

    idx = row_in * C + col_in
    val = tl.load(x_ptr + idx, mask=mask)
    res = tl.math.fmod(val, divisor_f)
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
            div_f = float(divisor.detach().reshape(-1).contiguous().cpu().tolist()[0]) \
                if divisor.numel() > 1 else float(divisor.item())
        else:
            div_f = float(divisor)

        s0 = int(shifts[0]) if len(shifts) > 0 else 0
        s1 = int(shifts[1]) if len(shifts) > 1 else 0

        orig_shape = x.shape
        x2 = x.reshape(x.size(0), -1).contiguous() if x.dim() != 2 else x.contiguous()
        R = x2.size(0)
        C = x2.size(1)
        n_elem = R * C
        out2 = torch.empty_like(x2)

        if C <= 256:
            BLK = triton.next_power_of_2(max(C, 1))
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
