import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_add_tile(XFULL, PFULL, OUT, ON, BLOCK_SIZE: tl.constexpr):
    # Elementwise over fully-expanded, contiguous, flattened operands:
    #     out[i] = sigmoid(XFULL[i]) + PFULL[i]
    # A fixed program grid tiles [0, ON): program `pid` owns blocks
    #   b = pid, pid+nprog, pid+2*nprog, ...
    # and each block covers elements [b*BLOCK_SIZE, (b+1)*BLOCK_SIZE).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    b = pid
    while b * BLOCK_SIZE < ON:
        offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < ON
        xv = tl.load(XFULL + offs, mask=mask)
        pv = tl.load(PFULL + offs, mask=mask)
        yv = tl.sigmoid(xv) + pv
        tl.store(OUT + offs, yv, mask=mask)
        b += nprog


class ModelNew(nn.Module):
    def __init__(self, parameter_size):
        super().__init__()
        if isinstance(parameter_size, (list, tuple)):
            shape = tuple(int(d) for d in parameter_size)
        else:
            shape = (int(parameter_size),)
        self.param = nn.Parameter(torch.randn(shape))

    def forward(self, x):
        out_shape = tuple(torch.broadcast_shapes(tuple(x.shape), tuple(self.param.shape)))
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        # Expand both operands to the broadcast output shape, flatten, and make
        # them dense so the pointer kernel reads a valid contiguous buffer.
        xe = torch.broadcast_to(x, out_shape).reshape(-1)
        pe = torch.broadcast_to(self.param, out_shape).reshape(-1)
        if not xe.is_contiguous():
            xe = xe.contiguous()
        if not pe.is_contiguous():
            pe = pe.contiguous()

        of = out.reshape(-1)
        ON = of.numel()
        if ON == 0:
            return out

        BLOCK_SIZE = 128
        NUM_PROG = 256  # fixed small grid; inner loop tiles with num_programs(0)
        _sigmoid_add_tile[(NUM_PROG,)](xe, pe, of, ON, BLOCK_SIZE=BLOCK_SIZE)
        return out
