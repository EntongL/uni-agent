import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(X, OUT, mod_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(X + offs, mask=mask)
    # xv is bool tensor: logical_not
    lnot = tl.logical_not(xv)  # bool
    # promote to fp32 and fmod by scalar mod_value
    fval = lnot.to(tl.float32)
    # emulate torch fmod(x, scalar) for float: tl.fmod supports tensor/tensor or tensor/sca
    res = tl.fmod(fval, tl.full((), mod_value, tl.float32))
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size
        self.input_tensor = torch.nn.Parameter(torch.FloatTensor(input_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        if N == 0:
            return out
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _ln_fmod_kernel[grid](x, out, self.mod_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
