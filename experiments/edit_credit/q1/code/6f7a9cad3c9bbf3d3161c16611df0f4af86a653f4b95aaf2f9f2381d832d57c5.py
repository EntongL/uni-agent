import torch
import triton
import triton.language as tl


@triton.jit
def _all_repeated_kernel(
    x_ptr, out_ptr,
    DIM,        # reduction dimension (0 or 1)
    M, N,       # logical (pre-repeat) rows, cols
):
    # repeat_interleave followed by all() along the same dim is equivalent to
    # all() along that dim of the original tensor (repeated values are identical).
    # DIM==0 -> output (N,), reduce over rows.
    # DIM==1 -> output (M,), reduce over cols.
    idx = tl.program_id(0)
    acc = 1  # int32 accumulator
    if DIM == 0:
        ocol = idx
        for m in range(M):
            v = tl.load(x_ptr + m * N + ocol).to(tl.int32)
            acc = acc & (v != 0).to(tl.int32)
    else:
        m = idx
        for n in range(N):
            v = tl.load(x_ptr + m * N + n).to(tl.int32)
            acc = acc & (v != 0).to(tl.int32)
    tl.store(out_ptr + idx, acc.to(tl.int1))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        DIM = self.reduction_dim
        if DIM == 0:
            out_shape = (N,)
            out_elems = N
        else:
            out_shape = (M,)
            out_elems = M
        out = torch.empty(out_shape, device=x.device, dtype=torch.bool)
        _all_repeated_kernel[(out_elems,)](x, out, DIM, M, N)
        return out
