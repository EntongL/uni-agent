import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    for it in range(0, tl.cdiv(n_elements, BLOCK * num_progs)):
        pid = it * num_progs + tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        x = tl.abs(x)
        # digamma via reflection + recurrence + asymptotic expansion
        # reflection: digamma(a) = -1/a + digamma(1+a), a in (0,1)
        small = x < 1.0
        result = tl.where(small, -1.0 / x, 0.0)
        a = tl.where(small, x + 1.0, x)
        a = tl.where(x == 0, 1.0, a)
        for _ in tl.static_range(7):
            result = result + 1.0 / a
            a = a + 1.0
        inv = 1.0 / a
        inv2 = inv * inv
        c = 691.0 / 32760.0
        c = c - inv2 * (5.0 / 660.0)
        c = c + inv2 * (1.0 / 240.0)
        c = c - inv2 * (1.0 / 252.0)
        c = c + inv2 * (1.0 / 120.0)
        c = c + inv2 * (1.0 / 12.0)
        poly = inv2 * c
        result = result + tl.log(a) - 0.5 * inv - poly
        result = tl.where(x == 0, float('-inf'), result)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.to(x.device) if not torch.is_tensor(x) else x
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        _abs_digamma_kernel[(256,)](x, out, n, BLOCK=BLOCK)
        return out
