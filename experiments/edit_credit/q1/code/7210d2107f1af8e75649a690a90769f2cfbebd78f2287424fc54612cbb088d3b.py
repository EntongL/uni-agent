import torch
import triton
import triton.language as tl


# Reference operator (effective):
#   mask   = torch.isnan(self.tensor)          # self.tensor = randn init -> all False normally
#   result = torch.isin(x, y)                  # bool, same shape as x
#   result[mask] = True
#   return result
#
# torch.isin(x_float32, y_int64): promote both to float32, elementwise exact equality,
# True where x[i] equals any element of y. We OR in isnan(self.tensor) to stay faithful.


@triton.jit
def _isin_isnan_kernel(
    X,            # *fp32  x flattened
    Y,            # *y-dtype  y (membership set)
    T,            # *fp32  self.tensor flattened (isnan source)
    OUT,          # *i1   result flattened (bool)
    n_total,      # i32   x.numel()
    y_numel,      # i32   y.numel()
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    x_off = pid * XBLOCK + tl.arange(0, XBLOCK)
    x_valid = x_off < n_total

    # x is float32 in the reference (randn). Load as fp32.
    x_val = tl.load(X + x_off, mask=x_valid, other=0.0).to(tl.float32)

    # y membership set loaded as a vector, widened to fp32 for the promoted compare.
    y_idx = tl.arange(0, YBLOCK)
    y_valid = y_idx < y_numel
    # other value chosen so masked lanes can never equal any real x (NaN != anything).
    y_raw = tl.load(Y + y_idx, mask=y_valid, other=float('nan'))
    y_val = y_raw.to(tl.float32)

    # 2D exact equality then OR-reduce across the y axis.
    eq = (x_val[:, None] == y_val[None, :]) & y_valid[None, :]
    hit = tl.max(tl.where(eq, 1, 0), 1)          # int1: any membership match

    # isnan(self.tensor) faithful OR term (all-False for randn init, robust if ever NaN).
    t_val = tl.load(T + x_off, mask=x_valid, other=0.0).to(tl.float32)
    t_nan = tl.math.isnan(t_val)

    res = (hit != 0) | t_nan
    tl.store(OUT + x_off, res, mask=x_valid)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(tensor_shape))
        self._tensor_shape = tuple(tensor_shape)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.contiguous()
        n_total = x.numel()

        y_in = y.reshape(-1)
        # keep y in a flat 1-D contiguous buffer the kernel can index
        y_numel = y_in.numel()
        # promote y to float32 so the pointer math + fp32 compare matches torch.isin promotion
        y_f32 = y_in.to(torch.float32).contiguous()

        T_flat = self.tensor.reshape(-1).contiguous()

        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        out_flat = out.view(-1)

        # y may be empty -> no membership hits; guard YBLOCK lower bound of 1.
        YBLOCK = max(1, _next_pow2(max(1, y_numel)))
        XBLOCK = 1024

        # fixed tile grid over the flattened element count (cdiv, not min-wrapped)
        grid = (triton.cdiv(n_total, XBLOCK),)
        _isin_isnan_kernel[grid](
            x_flat, y_f32, T_flat, out_flat,
            n_total, y_numel,
            XBLOCK=XBLOCK, YBLOCK=YBLOCK,
        )
        return out
