import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    mask = i < N
    vals = tl.load(x_ptr + i * N + i, mask=mask)
    tl.store(out_ptr + i, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        n = x.shape[0]
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        _diag_kernel[(1,)](x, out, n, BLOCK=triton.next_power_of_2(n))
        return out
