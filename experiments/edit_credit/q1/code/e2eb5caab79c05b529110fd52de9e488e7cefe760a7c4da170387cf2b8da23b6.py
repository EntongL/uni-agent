import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meanvar(X, Mean, Var,
             HW,
             BLOCK: tl.constexpr):
    # grid (B, C). reduce over the contiguous HW slice for (b,c).
    b = tl.program_id(0)
    c = tl.program_id(1)
    C = tl.num_programs(1)
    base = X + ((b * C + c) * HW)
    total = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    sq = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK)
    for j in tl.range(0, HW, BLOCK):
        m = (j + offs) < HW
        x = tl.load(base + (j + offs), mask=m, other=0.0)
        total += x
        sq += x * x
    mean = tl.sum(total) / HW
    var = tl.sum(sq) / HW - mean * mean
    idx = b * C + c
    tl.store(Mean + idx, mean)
    tl.store(Var + idx, var)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W, D = x.shape
        dev = x.device
        shift = self.roll_amount
        sb = shift % B
        sh = shift % H
        sw = shift % W

        HW = H * W * D
        R = torch.roll(x, shifts=(sb, sh, sw), dims=(0, 1, 2))

        # Triton reduce: per-(b,c) fp stats of the pre-rolled copy (== reference).
        mean = torch.empty(B * C, device=dev, dtype=torch.float32)
        var = torch.empty(B * C, device=dev, dtype=torch.float32)
        _meanvar[(B, C)](R, mean, var, HW, BLOCK=128)

        # affine over the rolled values with the module's own BN (weight/bias).
        bn = self.batchnorm
        scale = bn.weight / torch.sqrt(var.reshape(B, C, 1, 1, 1) + bn.eps)
        shiftv = bn.bias - mean.reshape(B, C, 1, 1, 1) * scale
        y = R * scale + shiftv
        return y
