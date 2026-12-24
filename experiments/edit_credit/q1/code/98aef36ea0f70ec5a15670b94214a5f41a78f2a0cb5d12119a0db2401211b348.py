import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    lx = tl.log2(x)
    # fmod(lx, 2.0) via C-definition: a - b*trunc(a/b)
    # trunc(y) = floor(y + 0.5*sign(y)); sign(y) = 2*(y>0) - 1
    y = lx / 2.0
    sign = 2.0 * (y > 0.0).to(tl.float32) - 1.0
    k = tl.floor(y + 0.5 * sign)
    res = lx - 2.0 * k
    tl.store(out_ptr + offsets, res, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = _next_pow2(n_elements)
        if BLOCK_SIZE > 1024:
            BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
