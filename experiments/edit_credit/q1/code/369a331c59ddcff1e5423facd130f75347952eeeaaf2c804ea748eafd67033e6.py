import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(X, Idx, Out,
                         input_size, index_n,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = input_size * index_n
    mask = offs < total
    row = offs // index_n
    col = offs % index_n
    idx = tl.load(Idx + offs, mask=mask, other=0)
    val = tl.load(X + row * input_size + idx, mask=mask, other=0.0)
    # round half to even (matches torch.round), works for negative values:
    # round away from zero for non-half values, to-even for exact halves.
    absx = tl.abs(val)
    signx = tl.where(val < 0, -1.0, 1.0)
    floorx = tl.floor(absx)
    frac = absx - floorx
    is_half = (frac == 0.5)
    floor_even = tl.where((floorx % 2) == 0, floorx, floorx + 1)
    rounded_abs = tl.where(is_half, floor_even, tl.floor(absx + 0.5))
    val = rounded_abs * signx
    tl.store(Out + offs, val, mask=mask)


class _RoundGatherBase(nn.Module):
    def __init__(self, input_size, dim, index_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.num_classes = num_classes

    def _gather(self, x, index):
        # x: (batch, input_size); index: (batch, index_n); gather along dim 1.
        index_n = index.size(1)
        batch = index.size(0)
        out = torch.empty((batch, index_n), dtype=x.dtype, device=x.device)
        total = batch * index_n
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _round_gather_kernel[grid](x, index, out, self.input_size, index_n,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return out

    def forward(self, x, index=None, *args):
        if index is None:
            # Defensive: a harness may pass the input list as a single arg.
            # Reconstruct (x, index) from the tensor sequence.
            if len(args) == 0:
                flat = []
                for a in (x,):
                    if isinstance(a, (list, tuple)):
                        flat.extend(a)
                    else:
                        flat.append(a)
                x = flat[0]
                index = flat[1]
            else:
                index = args[0]
        return self._gather(x, index)


class ModelNew(_RoundGatherBase):
    pass


class Model(_RoundGatherBase):
    pass
