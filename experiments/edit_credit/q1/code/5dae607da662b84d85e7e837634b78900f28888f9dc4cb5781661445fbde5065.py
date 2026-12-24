import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_div_kernel(x_ptr, out_ptr, n_elements, divisor, modulus,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    x = tl.load(x_ptr + idx, mask=mask)

    # fmod(x, modulus): for modulus == 1 the remainder is 0, so the whole
    # fmod step is the identity and the operator reduces to x / divisor.
    # Handle the general case with a sign-aware floor correction that avoids
    # any scalar control flow (which aborts on this NPU).
    q = tl.math.floor(x / modulus)
    s = tl.where(x >= 0, 1.0, -1.0)
    c = tl.where(s * (x - q * modulus) < 0.0, s, 0.0)
    r = x - (q + c) * modulus

    # y = r / divisor via reciprocal multiplication
    y = r * (1.0 / divisor)
    tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, modulus):
        super().__init__()
        self.divisor = divisor
        self.modulus = modulus

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _fmod_div_kernel[grid](
            x, out, n_elements,
            self.divisor, self.modulus,
            BLOCK=BLOCK,
        )
        return out
