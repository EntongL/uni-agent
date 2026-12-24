import torch
import triton
import triton.language as tl


@triton.jit
def _lnot_fmod_kernel(Xp, Op, mod_value, n_elements, BLOCK_SIZE: tl.constexpr):
    # One program handles BLOCK_SIZE consecutive elements; grid covers cdiv(n, BLOCK_SIZE).
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    # x arrives as a bool tensor of 0/1 bytes.  Widen to int32 so we can do an
    # *integer* logical_not without ever materialising a bool arithmetic op.
    xb = tl.load(Xp + offs, mask=mask, other=0).to(tl.int32)
    # torch.logical_not on a bool tensor is elementwise NOT; for bit in {0,1}
    # that is exactly (1 - bit).  torch.fmod(bool_tensor, pyfloat) then promotes
    # the bool operand to float32 before the float fmod, so we mirror that by
    # promoting the integer result to float32 here.
    ln = (1 - xb).to(tl.float32)
    # Broadcast the python float mod_value to a per-lane float32 vector.
    b = tl.full((BLOCK_SIZE,), mod_value, dtype=tl.float32)
    # torch.fmod(a, b) == a - b * trunc(a / b).  For this op ln is in {0.0,1.0}
    # and b>0, so q=ln/b is in [0, 0.5]; trunc(q) is q's floor.  We compute the
    # generic truncation branch so the kernel stays faithful if the workload's
    # sign/width changes, while remaining bit-identical to torch on the real
    # in-range values (no fma transform that could round near |a/b| ~ 2**24).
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
        # Match the reference return structure: a float32 tensor of x's shape.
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
