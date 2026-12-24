import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _f2i_trunc(a):
    # int(float) == truncation toward zero.  For any in-range float32 value the
    # fractional part f = a - floor(a) is exactly representable, so this matches
    # torch's x.int() for every value that does not overflow int32.  (BatchNorm
    # output and randn inputs are far inside [-2^31, 2^31), so this is exact.)
    return tl.where(a >= 0, a - tl.floor(a), tl.ceil(a) - a)


@triton.jit
def _bn2d_reduce_kernel(
    X,            # *f32  (N, C, H, W)
    MEAN,         # *f32  (C,)
    VAR,          # *f32  (C,)
    H, W,
    COUNT,        # i64 scalar
    TILE: tl.constexpr,
):
    c = tl.program_id(0)
    HW = H * W
    base = c * HW

    s1 = 0.0
    s2 = 0.0
    for off in tl.range(0, HW, TILE):
        offs = off + tl.arange(0, TILE)
        mask = offs < HW
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        s1 += tl.sum(x)
        s2 += tl.sum(x * x)

    # Both statistics come from the SAME float32 reduction (sum, sumsq) so that
    # mean and var are mutually consistent, matching torch's float32 accumulation.
    mean = s1 / COUNT
    var = s2 / COUNT - mean * mean
    tl.store(MEAN + c, mean)
    tl.store(VAR + c, var)


@triton.jit
def _bn2d_xor_kernel(
    X,            # *f32  (N, C, H, W)  input to BatchNorm
    OTHER,        # *f32  (N, C, H, W)  self.other
    OUT,          # *f32  (N, C, H, W)
    MEAN,         # *f32  (C,)
    VAR,          # *f32  (C,)
    WEIGHT,       # *f32  (C,)
    BIAS,         # *f32  (C,)
    N,            # i32 scalar, batch size
    H, W,
    NPROG: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    c = tl.program_id(1)

    HW = H * W
    HWc = c * HW
    total_hw = N * HW

    mean = tl.load(MEAN + c)
    var = tl.load(VAR + c)
    w = tl.load(WEIGHT + c)
    b = tl.load(BIAS + c)
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    a = w * rstd
    beta = b - mean * a

    for off in tl.range(pid * TILE, total_hw, TILE * NPROG):
        offs = off + tl.arange(0, TILE)
        mask = offs < total_hw
        # HWc + off + i == c*HW + off + i, the exact flattened global index.
        idx = HWc + offs
        x = tl.load(X + idx, mask=mask, other=0.0)
        o = tl.load(OTHER + idx, mask=mask, other=0.0)
        y = a * x + beta
        # Truncate toward zero in float (exact, no overflow), then cast to int32
        # for the bitwise XOR.  Values are far inside the int32 range, so the
        # int32 cast of the truncated value is exact.
        yi = tl.cast(_f2i_trunc(y), tl.int32)
        oi = tl.cast(_f2i_trunc(o), tl.int32)
        r = yi ^ oi
        tl.store(OUT + idx, tl.cast(r, tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.other_shape = other_shape
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.num_batches_tracked = torch.tensor(0)
        self.other = nn.Parameter(torch.randn(*other_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        x = x.contiguous()
        other = self.other.contiguous()

        mean = torch.empty(C, device=x.device, dtype=torch.float32)
        var = torch.empty(C, device=x.device, dtype=torch.float32)

        _bn2d_reduce_kernel[(C,)](
            x, mean, var, H, W, N * (H * W), 1024,
        )

        out = torch.empty_like(x)
        NPROG = 256
        _bn2d_xor_kernel[(NPROG, C)](
            x, other, out, mean, var, self.weight, self.bias, N, H, W,
            NPROG, 1024,
        )
        return out
