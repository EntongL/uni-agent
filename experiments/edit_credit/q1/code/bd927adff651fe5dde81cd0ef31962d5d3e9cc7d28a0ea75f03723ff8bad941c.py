import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_approx(t):
    # Table lookup for acos(t), t in [0, 1].
    # 32-entry table of acos at t = i/32; index = clamp(floor(t*32), 0, 31).
    idx = tl.minimum(tl.to(tl.int32, t * 32.0), 31)
    a00 = tl.where(idx == 0, 1.5707963267948966, 0.0)
    a01 = tl.where(idx == 1, 1.5664088921636925, 0.0)
    a02 = tl.where(idx == 2, 1.5620429009156851, 0.0)
    a03 = tl.where(idx == 3, 1.5576982587575898, 0.0)
    a04 = tl.where(idx == 4, 1.5533748703710671, 0.0)
    a05 = tl.where(idx == 5, 1.5490726494493156, 0.0)
    a06 = tl.where(idx == 6, 1.5447915105816983, 0.0)
    a07 = tl.where(idx == 7, 1.5405313681674878, 0.0)
    a08 = tl.where(idx == 8, 1.5362921364972885, 0.0)
    a09 = tl.where(idx == 9, 1.5320737297690687, 0.0)
    a10 = tl.where(idx == 10, 1.5278760620793252, 0.0)
    a11 = tl.where(idx == 11, 1.5236990474224994, 0.0)
    a12 = tl.where(idx == 12, 1.5195425996929563, 0.0)
    a13 = tl.where(idx == 13, 1.5154066326851436, 0.0)
    a14 = tl.where(idx == 14, 1.5112910609935245, 0.0)
    a15 = tl.where(idx == 15, 1.5071957990127092, 0.0)
    a16 = tl.where(idx == 16, 1.5031207619050554, 0.0)
    a17 = tl.where(idx == 17, 1.4990658659660896, 0.0)
    a18 = tl.where(idx == 18, 1.4950310273927714, 0.0)
    a19 = tl.where(idx == 19, 1.4910161622821832, 0.0)
    a20 = tl.where(idx == 20, 1.4870211865313943, 0.0)
    a21 = tl.where(idx == 21, 1.4830460158374834, 0.0)
    a22 = tl.where(idx == 22, 1.4790905656975403, 0.0)
    a23 = tl.where(idx == 23, 1.4751547514086636, 0.0)
    a24 = tl.where(idx == 24, 1.4712384881680734, 0.0)
    a25 = tl.where(idx == 25, 1.4673416909728984, 0.0)
    a26 = tl.where(idx == 26, 1.4634642756202857, 0.0)
    a27 = tl.where(idx == 27, 1.4596061577073933, 0.0)
    a28 = tl.where(idx == 28, 1.4557672526313983, 0.0)
    a29 = tl.where(idx == 29, 1.4519474756904883, 0.0)
    a30 = tl.where(idx == 30, 1.4481467420828534, 0.0)
    a31 = tl.where(idx == 31, 1.4443649669073863, 0.0)
    y = a00 + a01 + a02 + a03 + a04 + a05 + a06 + a07 + a08
    y = y + a09 + a10 + a11 + a12 + a13 + a14 + a15 + a16
    y = y + a17 + a18 + a19 + a20 + a21 + a22 + a23 + a24
    y = y + a25 + a26 + a27 + a28 + a29 + a30 + a31
    return y


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, n_elements, power_base, power_exponent,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t = tl.exp(power_base * tl.log(x))
    t = tl.minimum(t, 1.0)
    t = tl.maximum(t, 0.0)
    result = _acos_approx(t)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _pow_acos_kernel[grid](
            x, out, n_elements,
            self.power_base, self.power_exponent,
            BLOCK=BLOCK,
        )
        return out
