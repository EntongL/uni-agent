import torch
import triton
import triton.language as tl


@triton.jit
def _acos_log2_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # Compute acos(x) by inverting cos via Newton's method.
    # Solve cos(t) = x for t in [0, pi].
    # Better initial guess using a polynomial approx of acos.
    # acos(x) ~ pi/2 - x - x^3/6 - 3x^5/40  (Taylor about 0)
    x2 = x * x
    t = 1.5707963267948966 - x - (x * x2) / 6.0 - (3.0 * x * x2 * x2) / 40.0
    # Newton iterations: t_{k+1} = t_k - (cos(t_k) - x) / (-sin(t_k))
    for _ in tl.range(0, 12):
        c = tl.cos(t)
        s = tl.sin(t)
        s = tl.where(tl.abs(s) < 1e-14, 1e-14, s)
        t = t - (c - x) / (-s)
    result = tl.log2(t)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _acos_log2_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
