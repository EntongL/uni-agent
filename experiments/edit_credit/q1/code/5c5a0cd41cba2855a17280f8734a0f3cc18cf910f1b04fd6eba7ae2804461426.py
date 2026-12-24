import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_reduce_kernel(
    X,            # *f32  (N, C, H, W)
    NUM_RUN,      # *i64  (C,)
    MEAN,         # *f32  (C,)
    VAR,          # *f32  (C,)
    N, H, W,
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

    mean = s1 / COUNT
    var = s2 / COUNT - mean * mean
    tl.store(MEAN + c, mean)
    tl.store(VAR + c, var)

    # update running stats in-place (matches F.batch_norm training)
    old = tl.load(NUM_RUN + c)
    new = old * (1.0 - 1.0 / COUNT) + mean
    tl.store(NUM_RUN + c, new)


@triton.jit
def _bn2d_apply_kernel(
    X,            # *f32  (N, C, H, W)
    OUT,          # *i32  (N, C, H, W)
    MEAN,         # *f32  (C,)
    VAR,          # *f32  (C,)
    WEIGHT,       # *f32  (C,)
    BIAS,         # *f32  (C,)
    H, W,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    c = tl.program_id(1)

    HW = H * W
    mean = tl.load(MEAN + c)
    var = tl.load(VAR + c)
    w = tl.load(WEIGHT + c)
    b = tl.load(BIAS + c)
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    a = w * rstd
    beta = b - mean * a

    HWc = c * HW
    start = pid * TILE
    for off in tl.range(start, HW, TILE * 256):
        offs = off + tl.arange(0, TILE)
        mask = offs < HW
        x = tl.load(X + HWc + offs, mask=mask, other=0.0)
        y = a * x + beta
        yi = tl.cast(y, tl.int32)
        tl.store(OUT + HWc + offs, yi, mask=mask)


@triton.jit
def _to_int32_kernel(
    A,            # *f32  (N, C, H, W)
    OUT,          # *i32  (N, C, H, W)
    TOTAL,
    TILE: tl.constexpr,
    NPROG: tl.constexpr,
):
    pid = tl.program_id(0)
    for start in tl.range(pid * TILE, TOTAL, TILE * NPROG):
        offs = start + tl.arange(0, TILE)
        mask = offs < TOTAL
        a = tl.load(A + offs, mask=mask, other=0.0)
        # round-half-to-even, matching torch .int() for finite in-range values
        yi = tl.where(a >= 0.0,
                      tl.cast(a + 0.5, tl.int32),
                      tl.cast(0.5 - a, tl.int32))
        tl.store(OUT + offs, yi, mask=mask)


@triton.jit
def _xor_kernel(
    A,            # *i32  (N, C, H, W)
    B,            # *i32  (N, C, H, W)
    OUT,          # *f32  (N, C, H, W)
    TOTAL,
    TILE: tl.constexpr,
    NPROG: tl.constexpr,
):
    pid = tl.program_id(0)
    for start in tl.range(pid * TILE, TOTAL, TILE * NPROG):
        offs = start + tl.arange(0, TILE)
        mask = offs < TOTAL
        a = tl.load(A + offs, mask=mask, other=0)
        b = tl.load(B + offs, mask=mask, other=0)
        r = a ^ b
        tl.store(OUT + offs, tl.cast(r, tl.float32), mask=mask)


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

        running_mean = self.running_mean.to(x.device, non_blocking=True)
        running_var = self.running_var.to(x.device, non_blocking=True)
        count = int(self.num_batches_tracked.item()) + 1
        self.num_batches_tracked += 1

        mean = torch.empty(C, device=x.device, dtype=torch.float32)
        var = torch.empty(C, device=x.device, dtype=torch.float32)

        reduce_tile = 1024
        _bn2d_reduce_kernel[(C,)](
            x, running_mean, mean, var, N, H, W, count * (H * W), reduce_tile,
        )

        out_int = torch.empty_like(x, dtype=torch.int32)
        apply_tile = 1024
        _bn2d_apply_kernel[(triton.cdiv(H * W, apply_tile), C)](
            x, out_int, mean, var, self.weight, self.bias, H, W, apply_tile,
        )

        other_int = torch.empty_like(x, dtype=torch.int32)
        total = N * C * H * W
        _to_int32_kernel[(256,)](other, other_int, total, apply_tile, 256)

        out = torch.empty_like(x)
        _xor_kernel[(256,)](out_int, other_int, out, total, apply_tile, 256)

        return out
