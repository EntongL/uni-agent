import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_addcmul_apply(X, Out, Mean, Rstd, Weight, Bias, N, HW, eps, affine, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    v = tl.load(X + c * HW + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(Mean + c)
    rstd = tl.load(Rstd + c)
    if affine:
        weight = tl.load(Weight + c)
        bias = tl.load(Bias + c)
    else:
        weight = 1.0
        bias = 0.0
    y = (v - mean) * rstd * weight + bias
    y2 = y + y * y
    tl.store(Out + c * HW + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.eps = eps
        self.affine = affine

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        HW = H * W
        total = N * HW
        # Batch statistics over (N, H, W) for each channel c (train-mode BN semantics).
        xf = x.to(torch.float32)
        mean = xf.mean(dim=(0, 2, 3))  # [C]
        var = xf.var(dim=(0, 2, 3), unbiased=True)  # [C]
        rstd = 1.0 / torch.sqrt(var + self.eps)  # [C]
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE), C)
        _bn2d_addcmul_apply[grid](
            x,
            out,
            mean,
            rstd,
            self.batch_norm.weight,
            self.batch_norm.bias,
            N,
            HW,
            self.eps,
            self.affine,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
