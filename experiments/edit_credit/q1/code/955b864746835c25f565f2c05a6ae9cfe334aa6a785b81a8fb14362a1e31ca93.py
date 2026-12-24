import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_kernel(x_ptr, out_ptr,
                      R, C,
                      divisor,
                      s0, s1,
                      RMOD, CMOD,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = R * C
    mask = offs < total

    # destination linear index
    r_d = offs // C
    c_d = offs % C

    # source after roll: src_r = (r_d - s0) % R, src_c = (c_d - s1) % C
    # torch.roll(x, shift, dim): out[i] = x[(i - shift) % n]
    src_r = (r_d - s0) % RMOD
    src_c = (c_d - s1) % CMOD

    src_lin = src_r * C + src_c
    val = tl.load(x_ptr + src_lin, mask=mask)
    res = tl.fmod(val, divisor)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # flatten to 2D (R, C)
        if x.dim() == 1:
            R = 1
            C = x.numel()
            x2 = x.view(1, C)
        elif x.dim() == 2:
            R = shape[0]
            C = shape[1]
            x2 = x
        else:
            R = shape[0]
            C = x.numel() // shape[0]
            x2 = x.view(R, C)

        divisor_val = self.divisor
        if isinstance(divisor_val, torch.Tensor):
            divisor_scalar = float(divisor_val.item())
        else:
            divisor_scalar = float(divisor_val)

        s0 = int(self.shifts[0])
        s1 = int(self.shifts[1]) if len(self.shifts) > 1 else 0

        RMOD = R if R > 0 else 1
        CMOD = C if C > 0 else 1

        total = R * C
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        out = torch.empty_like(x2)
        _fmod_roll_kernel[grid](
            x2, out,
            R, C,
            divisor_scalar,
            s0, s1,
            RMOD, CMOD,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out.view(shape)
