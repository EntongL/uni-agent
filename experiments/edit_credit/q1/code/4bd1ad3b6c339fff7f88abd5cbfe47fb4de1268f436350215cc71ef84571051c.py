import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n):
    run = tl.zeros([], dtype=tl.float64)
    for i in range(0, n):
        v = tl.load(x_ptr + i)
        inv_v2 = 1.0 / (v * v)
        s = inv_v2 * (1.0 / 6.0
                      + inv_v2 * (-1.0 / 30.0
                      + inv_v2 * (1.0 / 42.0
                      + inv_v2 * (-1.0 / 30.0
                      + inv_v2 * (5.0 / 66.0)))))
        psi = tl.log(v) - 0.5 / v - s
        run += psi
        tl.store(out_ptr + i, run)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _digamma_cumsum_kernel[grid](x, out, n)
        return out
