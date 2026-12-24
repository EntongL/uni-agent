import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n):
    # Compute digamma for each element, then compute prefix sum.
    # Hardware doesn't support f64 arithmetic or store, so compute in f32
    # and store as f32. Python side will cast to f64.
    for i in range(0, n):
        s = tl.zeros((), dtype=tl.float32)
        for j in range(0, i + 1):
            xj = tl.load(x_ptr + j).to(tl.float32)
            inv_xj = 1.0 / xj
            inv_xj2 = inv_xj * inv_xj
            psi_xj = tl.log(xj) - 0.5 * inv_xj - (1.0 / 12.0) * inv_xj2 \
                + (1.0 / 120.0) * inv_xj2 * inv_xj2 \
                - (1.0 / 252.0) * inv_xj2 * inv_xj2 * inv_xj2 \
                + (1.0 / 240.0) * inv_xj2 * inv_xj2 * inv_xj2 * inv_xj2 \
                - (5.0 / 660.0) * inv_xj2 * inv_xj2 * inv_xj2 * inv_xj2 * inv_xj2
            s = s + psi_xj
        tl.store(out_ptr + i, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        # Kernel writes f32 results into a temporary f32 buffer
        tmp = torch.empty(n, dtype=torch.float32, device=x.device)
        _digamma_cumsum_kernel[(1,)](x, tmp, n)
        # Cast to f64 to match the reference output dtype
        return tmp.to(torch.float64)
