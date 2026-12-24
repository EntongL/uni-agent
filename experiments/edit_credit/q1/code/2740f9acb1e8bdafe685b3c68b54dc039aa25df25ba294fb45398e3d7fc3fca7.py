import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(x_ptr, out_ptr, R, C, N):
    # Each program computes one output element out[k] = squeezed[k, k].
    # For the squeezed 2D matrix (shape R x C, R == C == N) laid out in
    # contiguous memory, element [k, k] lives at flat offset k * C + k.
    # The kernel performs the squeeze + diagonal gather directly from the
    # raw contiguous input data, so no eager reshape is needed in Python.
    k = tl.program_id(0)
    val = tl.load(x_ptr + k * C + k)
    tl.store(out_ptr + k, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        # Count the dimensions that are not size 1 (these remain after squeeze).
        non1 = [s for s in shape if s != 1]
        if len(non1) == 0:
            # Squeezed tensor is a scalar; diag of a 0-d tensor has length 1.
            N = 1
            R = 1
            C = 1
        else:
            R = non1[0]
            C = non1[1]
            N = C
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        _squeeze_diag_kernel[(N,)](x, out, R, C, N)
        return out
