import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_addcmul_kernel(
    X, Y, W, B, RUN_MEAN, RUN_VAR,
    eps, momentum, N, HW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)  # one program per (batch, channel) pair

    n = HW
    base = X + pid.to(tl.int64) * n
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    cnt = 0
    for start in range(0, n, BLOCK_SIZE):
        cur = start + offs
        cmask = cur < n
        v = tl.load(base + cur, mask=cmask, other=0.0).to(tl.float32)
        acc += v
        acc2 += v * v
        cnt += tl.sum(tl.where(cmask, 1, 0), axis=0)

    cnt = cnt.to(tl.float32)
    mean = tl.sum(acc, axis=0) / cnt
    var = tl.sum(acc2, axis=0) / cnt - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + pid)
    b = tl.load(B + pid)

    out_base = Y + pid.to(tl.int64) * n
    for start in range(0, n, BLOCK_SIZE):
        cur = start + offs
        cmask = cur < n
        v = tl.load(base + cur, mask=cmask, other=0.0).to(tl.float32)
        yn = (v - mean) * rstd * w + b
        y = yn + yn * yn
        tl.store(out_base + cur, y, mask=cmask)

    # update running stats (unbiased, matching F.batch_norm)
    inv_cnt = 1.0 / cnt
    unbiased_var = var * (cnt / (cnt - 1.0))
    rm = tl.load(RUN_MEAN + pid)
    rv = tl.load(RUN_VAR + pid)
    tl.store(RUN_MEAN + pid, rm * (1.0 - momentum) + mean * momentum)
    tl.store(RUN_VAR + pid, rv * (1.0 - momentum) + unbiased_var * momentum)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn = self.batch_norm
        N, C, H, W = x.shape
        HW = H * W
        n = HW
        y = torch.empty_like(x)
        weight = bn.weight if self.affine else None
        bias = bn.bias if self.affine else None
        if weight is None:
            weight = torch.ones(C, device=x.device, dtype=x.dtype)
        if bias is None:
            bias = torch.zeros(C, device=x.device, dtype=x.dtype)

        rm = bn.running_mean if self.track_running_stats else None
        rv = bn.running_var if self.track_running_stats else None
        if rm is None:
            rm = torch.zeros(C, device=x.device, dtype=x.dtype)
        if rv is None:
            rv = torch.ones(C, device=x.device, dtype=x.dtype)

        if not self.training:
            rm = bn.running_mean
            rv = bn.running_var
            weight = bn.weight if self.affine else torch.ones(C, device=x.device, dtype=x.dtype)
            bias = bn.bias if self.affine else torch.zeros(C, device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (N * C,)
        if self.training:
            _bn2d_addcmul_kernel[grid](
                x, y, weight, bias, rm, rv,
                self.eps, self.momentum, N, HW,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            _bn2d_addcmul_kernel[grid](
                x, y, weight, bias, rm, rv,
                self.eps, self.momentum, N, HW,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return y
