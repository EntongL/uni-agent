import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, N):
    # x is the original 4D tensor (1, 1, N, N), contiguous.
    # After squeeze it becomes (N, N). out[i] = squeezed[i, i] = x[0, 0, i, i]
    # For a contiguous (1,1,N,N) tensor, x[0,0,i,i] is at flat index i*N + i
    idx = tl.program_id(0)
    val = tl.load(x_ptr + idx * N + idx)
    tl.store(out_ptr + idx, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape is (1, 1, N, N); squeeze gives (N, N)
        N = x.shape[2]
        out = torch.empty(N, device=x.device, dtype=x.dtype)
        _squeeze_diag_kernel[(N,)](x, out, N)
        return out
