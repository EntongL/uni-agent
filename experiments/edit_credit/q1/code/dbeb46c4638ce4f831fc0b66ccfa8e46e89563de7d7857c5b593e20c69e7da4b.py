import torch
import triton
import triton.language as tl


@triton.jit
def _all_reduce_kernel(
    x_ptr, out_ptr,
    OUTER,      # size of the output (number of programs)
    STRIDE_OUTER,  # element stride between consecutive outer indices
    INNER,      # number of elements to reduce along the reduction dim
):
    # out[outer] = all over x[outer * STRIDE_OUTER + inner] for inner in [0, INNER)
    outer = tl.program_id(0)
    base = outer * STRIDE_OUTER
    acc = 1
    for i in range(INNER):
        v = tl.load(x_ptr + base + i).to(tl.int32)
        acc = acc & (v != 0).to(tl.int32)
    tl.store(out_ptr + outer, acc.to(tl.int1))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_interleave_amount
        DIM = self.reduction_dim
        # repeat_interleave then all() along the same dim == all() along that dim.
        shape = x.shape
        if DIM == 0:
            outer = 1
            inner = shape[0]
            stride_outer = 1
            out_shape = tuple(shape[1:])
        else:
            outer = 1
            inner = 1
            stride_outer = 1
            for s in shape:
                outer = outer * s
                inner = inner * s
            # reduction over the last axis only; recompute properly below
            inner = shape[-1]
            stride_outer = inner
            out_shape = tuple(shape[:-1])
        out_elems = 1
        for s in out_shape:
            out_elems = out_elems * s
        out = torch.empty(out_shape, device=x.device, dtype=torch.bool)
        _all_reduce_kernel[(out_elems,)](x, out, out_elems, stride_outer, inner)
        return out
