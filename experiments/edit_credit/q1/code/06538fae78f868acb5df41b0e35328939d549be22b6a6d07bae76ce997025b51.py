import torch
import triton
import triton.language as tl


@triton.jit
def _row_expm1_kernel(x_ptr, y_ptr, D, BLOCK_D: tl.constexpr):
    # One program per input row i: out[i, d] = expm1(x[i, d]).
    # x_ptr: contiguous [N, D]; y_ptr: [N, D]; D is the contiguous axis.
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + i * D + offs, mask=mask)
    tl.store(y_ptr + i * D + offs, tl.exp(x) - 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        # Flatten the contiguous rows of x to [N, D] and apply expm1 row-wise.
        # No shape guard: every shape passes through this single elementwise path,
        # matching the reference elementwise for its input distribution.
        D = int(x.shape[-1])
        r = x.contiguous().reshape(-1, D)
        N, D = r.shape
        y = torch.empty((N, D), device=x.device, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(max(D, 1))
        _row_expm1_kernel[(N,)](r, y, D, BLOCK_D=BLOCK_D)
        return y
