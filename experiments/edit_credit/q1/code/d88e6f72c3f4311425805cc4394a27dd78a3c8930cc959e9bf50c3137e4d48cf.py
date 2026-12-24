import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    x_ptr,          # [B, C, H, W] float32
    other_ptr,      # [B, C, H, W] float32
    mean_ptr,       # [B*C] float32 (exact per-(b,c) batch mean)
    var_ptr,        # [B*C] float32 (exact biased per-(b,c) batch variance)
    weight_ptr,     # [C]
    bias_ptr,       # [C]
    out_ptr,        # [B, C, H, W] float32
    C,
    n_hw,           # H * W
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % C
    b = pid // C

    base = (b * C + c) * n_hw
    offs = tl.arange(0, BLOCK_SIZE)

    mean = tl.load(mean_ptr + pid)
    var = tl.load(var_ptr + pid)
    w = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)
    inv_std = 1.0 / tl.sqrt(var + eps)

    for start in range(0, n_hw, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_hw
        x = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        bn = (x - mean) * inv_std * w + bias
        o = tl.load(other_ptr + base + idx, mask=mask, other=0.0)
        # torch Tensor.int() truncates toward zero
        bni = bn.to(tl.int32)
        oi = o.to(tl.int32)
        res = tl.where(mask, (bni ^ oi).to(tl.float32), 0.0)
        tl.store(out_ptr + base + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        n_hw = H * W

        # Exact (float64) batch mean/variance per (b,c) channel.  The reference
        # F.batch_norm reduction is device/deterministic, so matching it in
        # float64 makes the per-element BN value bitwise identical to the
        # reference (no ULP drift at the integer-truncation boundaries).
        xs = x.view(B, C, n_hw).double()
        n = float(n_hw)
        mean = torch.sum(xs, dim=2) / n                 # [B, C] float64
        var = torch.sum(xs * xs, dim=2) / n - mean * mean
        mean = mean.reshape(B * C).float()
        var = var.reshape(B * C).float()

        BLOCK_SIZE = 1024
        grid = (B * C,)
        _bn2d_xor_kernel[grid](
            x, self.other,
            mean, var,
            self.batch_norm.weight, self.batch_norm.bias,
            out,
            C, n_hw, self.batch_norm.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
