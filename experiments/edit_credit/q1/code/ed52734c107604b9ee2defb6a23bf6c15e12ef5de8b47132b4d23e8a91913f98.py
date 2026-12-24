import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_exp_kernel(inp_ptr, out_ptr, expf, basef, N, IS_INT_EXP: tl.constexpr, INT_EXP: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(inp_ptr + offs, mask=mask)
    if IS_INT_EXP:
        if INT_EXP == 1:
            pw = xv
        elif INT_EXP == 2:
            pw = xv * xv
        elif INT_EXP == 3:
            pw = xv * xv * xv
        else:
            sq = xv * xv
            pw = sq * sq
    else:
        pw = tl.exp(expf * tl.log(xv))
    ov = tl.exp(pw * basef)
    tl.store(out_ptr + offs, ov, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exponent, base):
        super().__init__()
        self.input_data = nn.Parameter(torch.randn(input_size))
        self.exponent = exponent
        self.base = base

    def forward(self, x):
        flat_in = self.input_data.reshape(-1)
        N = flat_in.numel()
        oc = flat_in.contiguous()
        oflat = torch.empty((N,), device=oc.device, dtype=oc.dtype)
        BS = 128
        grid = (triton.cdiv(N, BS),)
        fe = float(self.exponent)
        bf = float(self.base)
        if fe.is_integer() and 1 <= fe <= 4:
            _pow_exp_kernel[grid](oc, oflat, fe, bf, N, True, int(self.exponent), BS)
        else:
            _pow_exp_kernel[grid](oc, oflat, fe, bf, N, False, 2, BS)
        return oflat.view(self.input_data.shape)


def get_inputs():
    return [torch.tensor([1.0])]


def get_init_inputs():
    return [10, 2, 0.5]
