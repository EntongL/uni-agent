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
    # Initial guess: linear map from x in [-1,1] to t in [pi,0].
    t = 1.5707963267948966 * (1.0 - x)  # ~ pi/2 * (1 - x)
    # Newton iterations: t_{k+1} = t_k - (cos(t_k) - x) / (-sin(t_k))
    for _ in tl.range(0, 8):
        c = tl.cos(t)
        s = tl.sin(t)
        # avoid division by zero near endpoints
        s = tl.where(tl.abs(s) < 1e-12, 1e-12, s)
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
