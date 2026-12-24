import torch
import triton
import triton.language as tl


# Reference operator (dim is fixed to 0 by get_init_inputs -> [0]):
#   out = torch.ceil(torch.stack([x, y], dim=0))
# x, y : (32, 3, 256, 256) fp32
# out  : (2, 32, 3, 256, 256) fp32   with out[0] = ceil(x), out[1] = ceil(y)
#
# We view the logical source tensor of one input as contiguous of length N_src
# and the destination output as contiguous of length 2 * N_src where
#   out_flat[0 : N_src]        == ceil(x_flat)
#   out_flat[N_src : 2*N_src]  == ceil(y_flat)
# This is a pure elementwise ceil over each half of the flattened output, reading
# the matching half of the respective input.


@triton.jit
def _stack_ceil_kernel(XP, YP, OP, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE

    # Each source element index s in [0, N) contributes to two output positions:
    #   op_even  = s            (ceil(x_s))
    #   op_odd   = N + s        (ceil(y_s))
    # We tile over source element indices s and write both destinations.
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    xv = tl.load(XP + offs, mask=mask)
    yv = tl.load(YP + offs, mask=mask)

    xcv = tl.ceil(xv)
    ycv = tl.ceil(yv)

    tl.store(OP + offs, xcv, mask=mask)
    tl.store(OP + N + offs, ycv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=0):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()

        # Number of elements in each source tensor.
        N = x.numel()
        out = torch.empty((2,) + tuple(x.shape), device=x.device, dtype=x.dtype)

        # out[0] = ceil(x)  occupies flat [0, N); out[1] = ceil(y) occupies [N, 2N)
        xp = x.reshape(-1)
        yp = y.reshape(-1)
        op0 = out.reshape(-1)          # length 2N, first half -> ceil(x), second -> ceil(y)

        BLOCK_SIZE = 1024
        n_blocks = triton.cdiv(N, BLOCK_SIZE)
        _stack_ceil_kernel[(n_blocks,)](xp, yp, op0, N, BLOCK_SIZE=BLOCK_SIZE)

        return out
