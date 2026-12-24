import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_div_kernel(x_ptr, out_ptr, params_ptr, n_elements, BLOCK: tl.constexpr):
    # params_ptr: [0]=divisor, [1]=modulus (float32)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    divisor = tl.load(params_ptr + 0).to(tl.float32)
    modulus = tl.load(params_ptr + 1).to(tl.float32)
    q = tl.floor(x / modulus)
    res = x - q * modulus
    res = res / divisor
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, modulus):
        super().__init__()
        self._divisor = float(divisor)
        self._modulus = float(modulus)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        params = torch.tensor([self._divisor, self._modulus],
                              dtype=torch.float32, device=x.device)
        _fmod_div_kernel[grid](
            x, out, params, n_elements, BLOCK=BLOCK
        )
        return out
