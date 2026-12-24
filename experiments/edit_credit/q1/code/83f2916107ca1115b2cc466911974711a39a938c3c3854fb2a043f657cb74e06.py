import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Reference (Model) is in TRAIN mode by default, so nn.BatchNorm2d computes
# batch statistics (mean/var over N*H*W per channel) each forward and uses
# eps=1e-5.  The kernel therefore computes those batch stats itself:
#   1) a per-channel reduction over the whole batch,
#   2) the affine normalize + int() + bitwise_xor against `other`.
#
# Reference fixed shape: batch_size=128, num_features=64, height=32, width=32.
# Grids are hard-coded for that shape (no dynamic min()); a per-channel kernel
# loops tiles with tl.program_id(0).


@triton.jit
def _bn_batch_stats_kernel(
    x_ptr,
    mean_ptr,
    var_ptr,
    NHW,  # elements per channel = N * H * W
    eps,
    BLK: tl.constexpr,
):
    c = tl.program_id(0)
    base = x_ptr + c * NHW
    offs = tl.arange(0, BLK)

    s1 = tl.zeros((BLK,), dtype=tl.float32)
    s2 = tl.zeros((BLK,), dtype=tl.float32)
    for start in range(0, NHW, BLK):
        mask = (start + offs) < NHW
        v = tl.load(base + start + offs, mask=mask, other=0.0).to(tl.float32)
        s1 += v
        s2 += v * v

    s1 = tl.sum(s1, axis=0)
    s2 = tl.sum(s2, axis=0)
    mean = s1 / NHW
    # unbiased (N-1) variance, matching nn.BatchNorm2d batch mode
    var = (s2 - s1 * s1 / NHW) / (NHW - 1)
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_eval_xor_kernel(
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
        # Match the reference: it is never put into eval mode, so forward
        # uses batch statistics (train mode).
        self.train()

    def forward(self, x):
        N, C, H, W = x.shape
        NHW = N * H * W
        device = x.device
        eps = self.batch_norm.eps

        x2 = x.contiguous().view(C, NHW)
        other2 = self.other.contiguous().view(C, NHW)
        out = torch.empty_like(x2, dtype=torch.float32)

        mean = torch.empty(C, dtype=torch.float32, device=device)
        var = torch.empty(C, dtype=torch.float32, device=device)

        grid = (C,)
        _bn_batch_stats_kernel[grid](x2, mean, var, NHW, eps, BLK=1024)
        _bn_eval_xor_kernel[grid](
            x2, other2,
            self.batch_norm.weight, self.batch_norm.bias,
            mean, var,
            out,
            NHW, eps,
            BLK=1024,
        )

        return out.view(N, C, H, W)
