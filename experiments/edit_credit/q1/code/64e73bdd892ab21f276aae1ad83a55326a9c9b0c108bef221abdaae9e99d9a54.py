import torch
import triton
import triton.language as tl


@triton.jit
def _sum_reduce_kernel(x_ptr, out_ptr, M, N, dim0: tl.constexpr,
                       BLOCK_SIZE: tl.constexpr):
    # out[r] = sum over the reduction axis of x[r, c] (dim0) or x[c, r] (not dim0).
    # A single generic kernel; the reduction axis and layout are chosen by the
    # runtime flag dim0, and the host dispatches launch config only.
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    total = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    if dim0:
        # reduction over M rows, output indexed by r in [0, N)
        for base in range(0, M, BLOCK_SIZE):
            cur = base + offs
            mask = cur < M
            vals = tl.load(x_ptr + cur * N + r, mask=mask, other=0.0)
            total += vals
    else:
        # reduction over N cols, output indexed by r in [0, M)
        for base in range(0, N, BLOCK_SIZE):
            cur = base + offs
            mask = cur < N
            vals = tl.load(x_ptr + r * N + cur, mask=mask, other=0.0)
            total += vals
    tl.store(out_ptr + r, tl.sum(total, 0))


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        x2 = x.contiguous()
        M = x2.shape[0]
        N = x2.shape[1]

        if dim == 0:
            dim0, out_len, block = True, N, 64
        else:
            dim0, out_len, block = False, M, 128

        out = torch.empty((out_len,), dtype=x2.dtype, device=x2.device)
        _sum_reduce_kernel[(out_len,)](x2, out, M, N, dim0=dim0,
                                       BLOCK_SIZE=block)
        return out
