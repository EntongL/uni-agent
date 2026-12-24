import torch
import triton
import triton.language as tl


@triton.jit
def _eq_pow_kernel(X, Y, Out, N, power_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    eq = (x == y).to(Out.dtype.element_ty)
    safe_eq = tl.where(eq > 0, eq, 1.0)
    out = tl.exp(power_value * tl.log(safe_eq))
    out = tl.where(eq > 0, out, 0.0)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_value):
        super().__init__()
        self.power_value = power_value

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        grid = (triton.cdiv(n, BLOCK),)
        _eq_pow_kernel[grid](x, y, out, n, self.power_value, BLOCK=BLOCK)
        return out
