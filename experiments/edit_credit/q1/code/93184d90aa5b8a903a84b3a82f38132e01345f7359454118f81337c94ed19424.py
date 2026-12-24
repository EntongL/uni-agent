import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(X, OUT, mod_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xb = tl.load(X + offs, mask=mask).to(tl.int32)
    # logical_not on bool bits: True(1)->0, False(0)->1
    ln = 1 - xb
    xf = ln.to(tl.float32)
    res = tl.fmod(xf, mod_value)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        n_elements = xc.numel()
        out = torch.empty(xc.shape, dtype=torch.float32, device=xc.device)
        if n_elements == 0:
            return out
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ln_fmod_kernel[grid](xc, out, self.mod_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
