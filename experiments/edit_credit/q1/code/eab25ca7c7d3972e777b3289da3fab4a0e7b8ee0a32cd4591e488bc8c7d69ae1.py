import torch
import triton
import triton.language as tl


# Reference operator (effective):
#   mask   = torch.isnan(self.tensor)          # self.tensor = randn init -> all False normally
#   result = torch.isin(x, y)                  # bool, same shape as x
#   result[mask] = True
#   return result
#
# torch.isin(x_fp32, y_int64): promote both to fp32, elementwise exact equality;
# True where x[i] equals ANY element of y. We OR in isnan(self.tensor) to stay faithful.
#
# Perf pattern for this backend: fixed grid of 256 programs, each looping strided tiles.
# Membership test done as a scalar loop over the (small) y set -> no 2D tile, no min/max.


@triton.jit
def _isin_isnan_kernel(
    X,            # *fp32  x flattened (contiguous)
    Y,            # *fp32  y flattened, pre-promoted to fp32 on host
    T,            # *fp32  self.tensor flattened (isnan source)
    OUT,          # *i1    result flattened (bool)
    n_total,      # i32    x.numel()
    XBLOCK: tl.constexpr,   # elements per tile
    YN: tl.constexpr,       # y.numel() (compile-time; small)
):
    pid = tl.program_id(0)
    NP = tl.num_programs(0)          # 256 fixed
    stride = NP * XBLOCK

    # strided tiling: program pid handles tiles pid*XBLOCK, pid*XBLOCK+stride, ...
    for base in tl.range(pid * XBLOCK, n_total, stride):
        off = base + tl.arange(0, XBLOCK)
        valid = off < n_total

        xv = tl.load(X + off, mask=valid, other=0.0).to(tl.float32)

        # membership: OR over every y element (scalar broadcast over the x tile)
        hit = tl.zeros([XBLOCK], dtype=tl.int1)
        for j in tl.static_range(YN):
            yj = tl.load(Y + j)                       # fp32 scalar
            hit = hit | (xv == yj)

        # faithful isnan(self.tensor) OR term (all-False for randn init)
        tv = tl.load(T + off, mask=valid, other=0.0).to(tl.float32)
        t_nan = (tv != tv)                            # IEEE NaN self-inequality

        tl.store(OUT + off, hit | t_nan, mask=valid)


# fixed launch grid per backend guidance (large elementwise tensor)
_GRID_PROGS = 256
_XBLOCK = 1024


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(tensor_shape))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        n_total = x.numel()

        x_f = x.view(-1)                                   # randn -> already contiguous
        t_f = self.tensor.view(-1)                         # randn param -> contiguous
        y_f32 = y.reshape(-1).to(torch.float32)            # tiny; matches isin fp32 promote
        yn = y_f32.numel()

        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        out_f = out.view(-1)

        _isin_isnan_kernel[(_GRID_PROGS,)](
            x_f, y_f32, t_f, out_f,
            n_total,
            XBLOCK=_XBLOCK, YN=yn,
        )
        return out
