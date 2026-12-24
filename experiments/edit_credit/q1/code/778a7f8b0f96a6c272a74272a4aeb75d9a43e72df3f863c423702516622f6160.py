import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is the squeezed 2D N x N matrix (contiguous). out is 1D of length N.
    # out[i] = x[i, i]
    idx = tl.program_id(0)
    row = idx * N
    val = tl.load(x_ptr + row + idx)
    tl.store(out_ptr + idx, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        N = x.shape[0]
        out = torch.empty(N, device=x.device, dtype=x.dtype)
        _squeeze_diag_kernel[(N,)](x, out, N, BLOCK=1)
        return out
