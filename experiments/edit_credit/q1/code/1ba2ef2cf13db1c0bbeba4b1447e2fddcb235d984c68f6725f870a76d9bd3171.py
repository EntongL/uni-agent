import torch
import triton
import triton.language as tl


@triton.jit
def _all_reduce_kernel(
    x_ptr, out_ptr,
    STRIDE_OUTER,   # element stride between consecutive outer indices
    INNER,          # number of elements to reduce along the reduction dim
    BLOCK: tl.constexpr,
):
    # out[outer] = all over x[outer * STRIDE_OUTER + inner] for inner in [0, INNER)
    outer = tl.program_id(0)
    base = outer * STRIDE_OUTER
    offs = tl.arange(0, BLOCK)
    mask = offs < INNER
    v = tl.load(x_ptr + base + offs, mask=mask, other=1).to(tl.int32)
    acc = tl.min(tl.where(v != 0, 1, 0), axis=0)
    tl.store(out_ptr + outer, acc.to(tl.int1))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        DIM = self.reduction_dim
        if x.dim() == 1:
            inner = x.shape[0]
            out_shape = (1,)
            outer = 1
            stride_outer = 1
        else:
            M = x.shape[0]
            N = x.shape[1]
            if DIM == 0:
                out_shape = (N,)
                outer = N
                stride_outer = 1
                inner = M
            else:
                out_shape = (M,)
                outer = M
                stride_outer = N
                inner = N
        out = torch.empty(out_shape, device=x.device, dtype=torch.bool)
        BLOCK = triton.next_power_of_2(max(1, inner))
        _all_reduce_kernel[(outer,)](x, out, stride_outer, inner, BLOCK=BLOCK)
        return out
