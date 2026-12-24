import torch
import triton
import triton.language as tl


@triton.jit
def _lnot_fmod_kernel(Xp, Op, mod_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    # x is bool; load raw 0/1 bytes and widen to int32 for integer logical_not.
    xb = tl.load(Xp + offs, mask=mask, other=0).to(tl.int32)
    # torch.logical_not on a bool tensor: elementwise 1 - bit for bit in {0,1}.
    ln = (1 - xb).to(tl.float32)            # promoted to float32 exactly as torch.fmod(bool, pyfloat) does
    b = tl.full((BLOCK_SIZE,), mod_value, dtype=tl.float32)
    # torch.fmod(a, b) == a - b * trunc(a / b). ln is non-negative here (0.0 or 1.0).
    q = ln / b
    trunc_q = tl.where(q >= 0.0, tl.floor(q), tl.ceil(q))
    res = ln - b * trunc_q
    tl.store(Op + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = mod_value
        self.input_tensor = torch.nn.Parameter(torch.FloatTensor(input_size))
        self._input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        n = xc.numel()
        out = torch.empty(xc.shape, dtype=torch.float32, device=xc.device)
        if n > 0:
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _lnot_fmod_kernel[grid](xc, out, float(self.mod_value), n, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.tensor([True, False, True, False], dtype=torch.bool)]


def get_init_inputs():
    return [4, 2.0]
