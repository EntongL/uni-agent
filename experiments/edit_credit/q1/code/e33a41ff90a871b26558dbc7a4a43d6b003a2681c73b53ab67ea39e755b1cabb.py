import torch
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_kernel(x_ptr, y_ptr, D, N, BLOCK_D: tl.constexpr):
    # out[i, j, d] = expm1(x[i, d]); one program per input row i.
    # x_ptr: contiguous [N, D]; y_ptr: [N, N, D]
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    ev = tl.exp(tl.load(x_ptr + i * D + offs, mask=mask)) - 1.0
    for j in range(N):
        tl.store(y_ptr + (i * N + j) * D + offs, ev, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        # Contiguous first: the reference stacks torch.expm1(x[i]) along dim 0,
        # which is shape-independent.  A non-contiguous view of x must not change
        # the result, so flatten a contiguous copy into rows [N, D].
        orig_shape = x.shape
        D = int(x.shape[-1])
        x = x.contiguous()
        r = x.reshape(-1, D)
        N, D = r.shape
        y = torch.empty((N, N, D), device=x.device, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(max(D, 1))
        _stack_expm1_kernel[(N,)](r, y, D, N, BLOCK_D=BLOCK_D)
        return y
