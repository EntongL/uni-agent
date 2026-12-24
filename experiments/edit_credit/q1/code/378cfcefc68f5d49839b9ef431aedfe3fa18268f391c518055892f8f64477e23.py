import torch
import triton
import triton.language as tl


@triton.jit
def _lnfmod_kernel(X, OUT, mod_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xb = tl.load(X + offs, mask=mask)
    # logical_not on bool
    inv = (xb == 0)  # True where original was False
    val = tl.where(inv, 1.0, 0.0).to(tl.float32)
    # fmod(val, mod_value): val in {0,1}; use libdevice-style fmod via remainder
    r = tl.math.fmod(val, tl.full((), mod_value, tl.float32))
    tl.store(OUT + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _lnfmod_kernel[grid](x, out, self.mod_value, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
