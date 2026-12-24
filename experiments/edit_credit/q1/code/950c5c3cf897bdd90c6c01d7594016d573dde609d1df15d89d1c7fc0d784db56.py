import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_kernel(X, OUT,
                         C, HW,
                         TILE_HW: tl.constexpr):
    # Program handles one (b, c, hw_tile).
    # m[b,c,hw] = mean over c' of x[b,c',hw]; then softmax over c (dim=1).
    b = tl.program_id(0)
    c = tl.program_id(1)
    hw_blk = tl.program_id(2)

    hw_off = hw_blk * TILE_HW + tl.arange(0, TILE_HW)
    x_ptrs = X + b * C * HW + hw_off

    acc = tl.zeros((TILE_HW,), dtype=X.dtype.element_ty)
    for cp in range(C):
        v = tl.load(x_ptrs + cp * HW)
        acc += v
    mval = acc / C  # (TILE_HW,) mean over c'

    # softmax over dim=1 (c). mval identical across c for a given (b,hw):
    # max = mval, exp(mval-mval)=1 per element, sum over the C copies = C.
    # Each program only sees its own c slice (mval), so reconstruct the
    # full-c softmax: since all C entries equal mval, out = 1/C for every c.
    # Compute faithfully via max/exp/sum over the C identical values.
    em = tl.exp(mval - mval)  # = 1 (TILE_HW,)
    ssum = em * C             # sum over C identical exp terms
    out_val = em / ssum       # = 1/C

    tl.store(OUT + (b * C + c) * HW + hw_off, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        orig_shape = x.shape
        nd = x.dim()
        batch_size = x.shape[0]
        C = x.shape[1]
        HW = 1
        for i in range(2, nd):
            HW *= x.shape[i]
        x3 = x.reshape(batch_size, C, HW)
        out = torch.empty((batch_size, C, HW), dtype=torch.float32, device=x.device)

        TILE_HW = 32
        grid = (batch_size, C, triton.cdiv(HW, TILE_HW))
        _mean_softmax_kernel[grid](x3, out, C, HW, TILE_HW=TILE_HW)

        out = out.to(x.dtype)
        return out.reshape(orig_shape)


def get_inputs():
    return [torch.randn(128, 1, 32, 32)]


def get_init_inputs():
    return [10]
