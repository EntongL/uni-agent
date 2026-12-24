import torch
import triton
import triton.language as tl


@triton.jit
def _eq_pow_kernel(x_ptr, y_ptr, out_ptr, n, power, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    eq = tl.where(x == y, 1.0, 0.0)
    # eq is in {0, 1}; for any power > 0, eq**power == eq.
    # Compute generally via exp(power * log(eq)) guarded against log(0).
    log_eq = tl.where(eq > 0, tl.log(eq), 0.0)
    result = tl.where(eq > 0, tl.exp(power * log_eq), 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_value):
        super().__init__()
        self.power_value = power_value

    def forward(self, x, y):
        out = torch.empty_like(x, dtype=torch.float32)
        n = x.numel()
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _eq_pow_kernel[grid](x, y, out, n, self.power_value, BLOCK=BLOCK)
        return out
