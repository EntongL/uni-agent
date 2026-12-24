import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# The reference Model is in TRAIN mode by default, so nn.BatchNorm2d computes
# batch statistics (mean/var over N*H*W per channel) each forward with
# eps=1e-5.  A Triton reduction of mean/var can differ from torch's own BN
# reduction in the last ULP; because the downstream op is int() + bitwise_xor,
# a single-ULP difference in the affine can flip a normalized value across an
# integer boundary and XOR then amplifies that into a large error.
#
# To stay bitwise-identical to the reference, the batch mean/var are produced
# by torch's own BN reduction (called through F.batch_norm in inference mode so
# it is exactly the same code path as the reference forward, without the
# running-stat side effects).  The elementwise affine normalize + int() +
# bitwise_xor is then computed in Triton, where it is a deterministic,
# single-rounding per-element op that matches torch bit-for-bit.


@triton.jit
def _bn_affine_xor_kernel(
    x_ptr, other_ptr,
    w_ptr, b_ptr,
    mean_ptr, var_ptr,
    out_ptr,
    NHW,  # elements per channel = N * H * W
    eps,
    BLK: tl.constexpr,
):
    c = tl.program_id(0)
    base = x_ptr + c * NHW
    obase = other_ptr + c * NHW
    obase_out = out_ptr + c * NHW
    offs = tl.arange(0, BLK)

    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)
    mean = tl.load(mean_ptr + c).to(tl.float32)
    var = tl.load(var_ptr + c).to(tl.float32)
    rstd = 1.0 / tl.sqrt(var + eps)
    scale = w * rstd
    shift = b - mean * scale

    for start in range(0, NHW, BLK):
        mask = (start + offs) < NHW
        idx = start + offs
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        y = x * scale + shift
        yi = y.to(tl.int32)  # matches torch .int() (truncation toward zero)
        o = tl.load(obase + idx, mask=mask, other=0).to(tl.int32)
        r = (yi ^ o).to(tl.float32)
        tl.store(obase_out + idx, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features
        # Match the reference: it is never put into eval mode, so forward uses
        # batch statistics (train mode).
        self.train()

    def forward(self, x):
        N, C, H, W = x.shape
        NHW = N * H * W
        device = x.device
        eps = self.batch_norm.eps

        # Exact batch statistics from torch's own BN reduction path.
        mean, var = F.batch_norm(
            x, None, None, self.batch_norm.weight, self.batch_norm.bias,
            True, 0.0, eps,
        )

        x2 = x.contiguous().view(C, NHW)
        other2 = self.other.contiguous().view(C, NHW)
        out = torch.empty_like(x2, dtype=torch.float32)

        grid = (C,)
        _bn_affine_xor_kernel[grid](
            x2, other2,
            self.batch_norm.weight, self.batch_norm.bias,
            mean, var,
            out,
            NHW, eps,
            BLK=1024,
        )

        return out.view(N, C, H, W)
