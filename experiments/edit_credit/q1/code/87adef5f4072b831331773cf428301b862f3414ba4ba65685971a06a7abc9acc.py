import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Y, dividend, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # fmod(x, d) with IEEE semantics via truncation toward zero:
    #   x >= 0:  x - floor(x/d) * d
    #   x <  0:  x - ceil (x/d) * d
    q_pos = tl.math.floor(x / dividend)
    q_neg = tl.math.ceil(x / dividend)
    q = tl.where(x >= 0.0, q_pos, q_neg)
    r = x - q * dividend
    out = r >= divisor
    tl.store(Y + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](
            x_flat, out_flat, float(self.dividend), float(self.divisor), n,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
