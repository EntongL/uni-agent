import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(Xp, Op, mod_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    # load bool as int8 pointer values (0/1)
    xb = tl.load(Xp + offs, mask=mask, other=0).to(tl.int32)
    # logical_not of bool: 1 - x for x in {0,1}
    ln = 1 - xb
    a_f = ln.to(tl.float32)
    b_f = tl.full((1,), mod_value, dtype=tl.float32)
    # fmod(a, b) = a - b * trunc(a / b); a is non-negative (0 or 1)
    t = a_f / b_f
    trunc_t = tl.where(t >= 0, tl.floor(t), tl.ceil(t))
    res = a_f - b_f * trunc_t
    tl.store(Op + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = mod_value
        self.input_tensor = torch.nn.Parameter(torch.FloatTensor(input_size))
        self._n = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        if n == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _ln_fmod_kernel[grid](x, out, float(self.mod_value), n, BLOCK_SIZE=BLOCK_SIZE)
        return out
