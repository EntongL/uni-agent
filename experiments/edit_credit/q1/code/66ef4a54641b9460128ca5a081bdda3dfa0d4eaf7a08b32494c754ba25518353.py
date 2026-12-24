import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(Xp, Op, numel, mod_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    # Load bool elements, then to int
    xb = tl.load(Xp + offs, mask=mask, other=0).to(tl.int32)
    # logical_not: 1 - x (x in {0,1})
    ln = (1 - xb).to(tl.float32)
    # fmod with mod_value
    res = tl.fmod(ln, mod_value)
    tl.store(Op + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        if numel == 0:
            return out
        BLOCK_SIZE = 128
        if numel <= BLOCK_SIZE:
            BLOCK_SIZE = max(16, triton.next_power_of_2(numel))
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _ln_fmod_kernel[grid](x, out, numel, self.mod_value, BLOCK_SIZE=BLOCK_SIZE)
        return out
