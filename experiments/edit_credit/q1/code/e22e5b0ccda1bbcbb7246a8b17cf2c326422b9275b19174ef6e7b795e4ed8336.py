import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is the raw 4D tensor (1, 1, N, N); squeeze -> (N, N)
    # diagonal element i is at flat index i * N + i
    i = tl.arange(0, BLOCK)
    mask = i < N
    vals = tl.load(x_ptr + i * N + i, mask=mask)
    tl.store(out_ptr + i, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        _squeeze_diag_kernel[(1,)](x, out, n, BLOCK=triton.next_power_of_2(n))
        return out
