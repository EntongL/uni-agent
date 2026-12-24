import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

# SELU constants (match torch.nn.SELU defaults exactly)
_ALPHAF = 1.10078301880407347
_SCALEF = 1.0507009873554804934193349852946


@triton.jit
def _bilinear_selu_kernel(
    x_ptr,          # *f32  (M, IN)  both bilinear inputs are x
    w1_ptr,         # *f32  (OUT, IN)
    w2_ptr,         # *f32  (OUT, IN)
    bias_ptr,       # *f32  (OUT,)
    out_ptr,        # *f32  (M, OUT)
    M, OUT, IN,
    BLOCK_M: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_IN: tl.constexpr,
    SELU_ALPHA: tl.constexpr,
    SELU_SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_o = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # sample axis
    ro = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)  # out-feature axis

    acc = tl.zeros((BLOCK_M, BLOCK_OUT), dtype=tl.float32)
    # loop over IN in tiles
    for j0 in tl.range(0, IN, BLOCK_IN):
        rj = j0 + tl.arange(0, BLOCK_IN)
        x_tile = tl.load(x_ptr + rm[:, None] * IN + rj[None, :])          # (BM, BI)
        w1_tile = tl.load(w1_ptr + ro[None, :] * IN + rj[:, None])         # (BI, BO)
        w2_tile = tl.load(w2_ptr + ro[None, :] * IN + rj[:, None])         # (BI, BO)
        w_tile = (w1_tile + w2_tile).to(tl.float32)                         # (BI, BO)
        acc += tl.dot(x_tile, w_tile)

    # bias broadcast over M
    bias_tile = tl.load(bias_ptr + ro).to(tl.float32)                       # (BO,)
    acc += bias_tile[None, :]

    # SELU elementwise
    selu_alpha = SELU_ALPHA
    selu_scale = SELU_SCALE
    # out = scale * (x if x > 0 else alpha * (exp(x) - 1))
    xval = acc
    pospart = tl.where(xval > 0.0, xval, selu_alpha * (tl.exp(xval) - 1.0))
    res = selu_scale * pospart

    out_ptrs = out_ptr + rm[:, None] * OUT + ro[None, :]
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.bmm = nn.Bilinear(in_features, in_features, out_features)
        self.selu = nn.SELU()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        M, IN = x.shape
        OUT = self.out_features

        w1 = self.bmm.weight1  # (OUT, IN)
        w2 = self.bmm.weight2  # (OUT, IN)
        bias = self.bmm.bias   # (OUT,)

        # alpha/scale must match torch.nn.SELU exactly
        alpha = float(self.selu.alpha)
        scale = float(self.selu.scale)

        out = torch.empty((M, OUT), dtype=torch.float32, device=dev)

        BLOCK_M = 64 if M >= 64 else triton.next_power_of_2(M)
        BLOCK_OUT = 64 if OUT >= 64 else triton.next_power_of_2(OUT)
        BLOCK_IN = min(triton.next_power_of_2(IN), 64)

        # Ensure dims are at least 16 for tl.dot
        BM = max(BLOCK_M, 16)
        BO = max(BLOCK_OUT, 16)
        BI = max(BLOCK_IN, 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(OUT, BO))
        _bilinear_selu_kernel[grid](
            x, w1, w2, bias, out,
            M, OUT, IN,
            BLOCK_M=BM, BLOCK_OUT=BO, BLOCK_IN=BI,
            SELU_ALPHA=alpha, SELU_SCALE=scale,
        )
        return out
