import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nanrowsum_kernel(X, OUT, R, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * R + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < R
    x = tl.load(X + offs, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    # nan-aware nansum: NaN != NaN, so (xf == xf) is False exactly for NaN;
    # zero out NaN lanes before summing. Inputs are finite floats (randn),
    # so no +/-inf lanes occur.
    xf = tl.where(xf == xf, xf, 0.0)
    s = tl.sum(xf, 0)
    tl.store(OUT + pid, s.to(OUT.dtype.element_ty))


def _normalize_shape(new_shape, ndim):
    out = list(new_shape)
    neg = [i for i, v in enumerate(out) if (isinstance(v, int) and v < 0)]
    if len(neg) > 1:
        raise ValueError("more than one -1 in new_shape")
    if len(neg) == 1:
        idx = neg[0]
        known = 1
        for v in out:
            if isinstance(v, int) and v >= 0:
                known *= v
        if known == 0:
            out[idx] = 0
        else:
            out[idx] = ndim // known
    return tuple(int(v) for v in out)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        shape = _normalize_shape(self.new_shape, x.numel())
        M = int(shape[0])
        R = x.numel() // M
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        # R is a power of two for this operator; next_power_of_2 keeps BLOCK_SIZE
        # tight while guaranteeing it is a valid Triton block size.
        BLOCK_SIZE = triton.next_power_of_2(R)
        _nanrowsum_kernel[(M,)](x, out, R, BLOCK_SIZE=BLOCK_SIZE)
        return out
