import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    # Each program owns one output diagonal element k and computes
    # out[k] = x[k, k] of the squeezed 2D matrix (shape M x N, M == N).
    pid = tl.program_id(0)
    if pid < N:
        val = tl.load(x_ptr + pid * N + pid)
        tl.store(out_ptr + pid, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        if x.dim() == 0:
            return x.reshape(1)
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        _squeeze_diag_kernel[(N,)](x, out, M, N, BLOCK_SIZE=1)
        return out
