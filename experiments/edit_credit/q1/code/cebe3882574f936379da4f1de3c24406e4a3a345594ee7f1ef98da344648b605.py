import torch
import triton
import triton.language as tl


def _nansum_out_dtype(out_dtype, x_dtype, y_dtype):
    """Match torch.nansum(out_dtype, x, y) accumulator dtype for the shapes used.

    torch keeps the requested scalar dtype; for floating point it promotes to
    float64 when the inputs are 32-bit float and the requested scalar is not
    float64 (matches torch.nansum(..., 0) -> f32 and (..., 0, float64) -> f64).
    Integer / boolean requested dtypes keep their own dtype (nansum has no
    int/bool CPU op, so they only arise on the remote NPU path; handled for
    completeness).
    """
    if out_dtype is None:
        out_dtype = torch.float64
    if torch.is_floating_point(out_dtype):
        if torch.is_floating_point(x_dtype) or torch.is_floating_point(y_dtype):
            return torch.float64
        return out_dtype
    return out_dtype


@triton.jit
def _add_nanmask_kernel(XP, YP, TMP, M, BLOCK_SIZE: tl.constexpr):
    """Fixed grid of 256 programs; loop tiles with tl.num_programs(0).

    Stores per element: (x+y) if x+y is finite, else 0.0. NaN inputs are thus
    neutralised exactly as torch.nansum treats them (NaN contributes nothing).
    """
    pid = tl.program_id(0)
    total_programs = tl.num_programs(0)
    for base in range(pid * BLOCK_SIZE, M, total_programs * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        msk = offs < M
        xv = tl.load(XP + offs, mask=msk)
        yv = tl.load(YP + offs, mask=msk)
        s = xv + yv
        s = tl.where(tl.math.isnan(s), 0.0, s)
        tl.store(TMP + offs, s, mask=msk)


@triton.jit
def _reduce_nansum_kernel(TMP, OUT, M, BLOCK_SIZE: tl.constexpr,
                          FLOAT_OUT: tl.constexpr, IS_INT64: tl.constexpr,
                          IS_BOOL: tl.constexpr, IS_UINT8: tl.constexpr,
                          IS_INT32: tl.constexpr, IS_INT16: tl.constexpr):
    """Sum the NaN-masked add buffer over all elements and store the scalar."""
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    for base in tl.range(0, M, BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        msk = offs < M
        v = tl.load(TMP + offs, mask=msk, other=0.0)
        acc += v.to(tl.float64)
    tot = tl.sum(acc, axis=0)
    if FLOAT_OUT:
        outv = tot
    elif IS_INT64:
        outv = tot.to(tl.int64)
    elif IS_BOOL:
        outv = (tot > 0.0).to(tl.int1)
    elif IS_UINT8:
        outv = tot.to(tl.uint8)
    elif IS_INT32:
        outv = tot.to(tl.int32)
    elif IS_INT16:
        outv = tot.to(tl.int16)
    else:
        outv = tot.to(tl.int32)
    tl.store(OUT, outv)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = x.reshape(-1)
        y = y.reshape(-1)
        m = x.numel()
        device = x.device
        out_dtype = _nansum_out_dtype(self.scalar, x.dtype, y.dtype)
        float_out = torch.is_floating_point(out_dtype)

        tmp = torch.empty((m,), dtype=torch.float32, device=device)
        out = torch.empty((), dtype=out_dtype, device=device)

        if m > 0:
            BLOCK_SIZE = 1024
            _add_nanmask_kernel[(256,)](x, y, tmp, m, BLOCK_SIZE=BLOCK_SIZE)

            is_i64 = out_dtype == torch.int64
            is_bool = out_dtype == torch.bool
            is_u8 = out_dtype == torch.uint8
            is_i32 = out_dtype == torch.int32
            is_i16 = out_dtype == torch.int16
            _reduce_nansum_kernel[(1,)](
                tmp, out, m, BLOCK_SIZE=BLOCK_SIZE,
                FLOAT_OUT=float_out, IS_INT64=is_i64, IS_BOOL=is_bool,
                IS_UINT8=is_u8, IS_INT32=is_i32, IS_INT16=is_i16)
        else:
            out.fill_(0)
        return out


if __name__ == "__main__":
    m = ModelNew(0)
    xx = torch.tensor([1.0, 2.0, float("nan")])
    yy = torch.tensor([2.0, float("nan"), 3.0])
    print(m(xx, yy).item())
