import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles one diagonal element i (0..N-1).
    pid = tl.program_id(0)
    if pid < N:
        xval = tl.load(X + pid * (N + 1))
        tl.store(Y + pid, xval)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        N = x.shape[0]
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        _diag_kernel[(N,)](x, out, N, BLOCK_SIZE=1)
        return out
