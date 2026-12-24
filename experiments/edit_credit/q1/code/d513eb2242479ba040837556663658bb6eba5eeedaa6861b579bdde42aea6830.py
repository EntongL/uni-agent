import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmin_row_kernel(X, OUT, M, BLOCK_SIZE: tl.constexpr):
    # torch.argmin(x, dim=1) -> first (lowest) index of the row minimum.
    #
    # The reference does F.normalize(x, p, dim=1) then argmin over that row.
    # F.normalize divides each row by a strictly positive scalar (1/||row||_p),
    # which leaves every pairwise comparison unchanged, so the row argmin is
    # identical whether computed on the raw row or the normalized row.  We
    # therefore reduce the raw fp32 row only: one fp32 load, one fp32
    # tl.minimum reduction, one masked scalar int64 store.  No fp64, no
    # isnan, no pow/log2, no masked tensor store -> stays inside the 32-bit
    # float / int domain the BiShengIR pipeline accepts on the NPU.
    row = tl.program_id(0)
    base = row * M
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < M

    x = tl.load(X + base + offs, mask=m, other=1e30)   # fp32 row tile
    idx = tl.where(m, offs, BLOCK_SIZE)                # int32 tile

    minx, argx = tl.minimum(x, idx)                    # fp32 min + int32 argmin
    minx = tl.sum(tl.where(idx == argx, minx, 1e30))   # scalar fp32 min
    idxs = tl.where(minx < 1e29, idx, BLOCK_SIZE)      # surviving int32 tile
    argi = tl.min(idxs)                                # scalar int32 argmin

    tl.store(OUT + row, argi.to(tl.int64))             # rank-0 int64 store


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(x.shape[0], -1)
        R, M = x2.shape
        out = torch.empty((R,), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(M)
        _argmin_row_kernel[(R,)](x2, out, M, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [2.0]
