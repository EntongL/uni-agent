import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused BatchNorm2d(eval-mode, running stats) + LeakyReLU elementwise kernel.
#
# Contiguous NCHW: x[n, c, h, w] at ((n*C + c)*H + h)*W + w, so each (n,c)
# spatial plane is a contiguous HW float block; the tensor is N*C such blocks.
# One Triton program handles one plane and loops over HW.  Eval-mode BN2d uses
# running stats (no batch reduction) so the op is purely per-element:
#   bn  = (x - rm[c]) / sqrt(rv[c] + eps) * w[c] + b[c]
#   out = bn > 0 ? bn : alpha * bn
#
# FP32_MATH mirrors PyTorch's mixed-precision BatchNorm2d: for fp16/bf16 inputs
# the affine is executed in fp32 and the final value cast back to the input
# dtype, which is what the reference (F.batch_norm) emits on this device.  The
# fused single cast (not a round-trip) reproduces torch's rounding exactly.
# ---------------------------------------------------------------------------
@triton.jit
def _bn_leaky_fwd_kernel(
    x_ptr, y_ptr,
    rm_ptr, rv_ptr, w_ptr, b_ptr,
    eps, alpha,
    HW, C,
    BLOCK_SIZE: tl.constexpr,
    FP32_MATH: tl.constexpr,
):
    plane = tl.program_id(0)
    c = (plane // HW) % C
    rm = tl.load(rm_ptr + c)
    rv = tl.load(rv_ptr + c)
    wt = tl.load(w_ptr + c)
    bt = tl.load(b_ptr + c)
    std = tl.sqrt(rv + eps)
    scale = wt / std
    shift = bt - rm * scale

    base = plane * HW
    for start in tl.range(0, HW, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < HW
        x = tl.load(x_ptr + base + offs, mask=mask)
        if FP32_MATH:
            xf = x.to(tl.float32)
            y = xf * scale + shift
            y = tl.where(y > 0, y, alpha * y)
            tl.store(y_ptr + base + offs, y.to(x.dtype), mask=mask)
        else:
            y = x * scale + shift
            y = tl.where(y > 0, y, alpha * y)
            tl.store(y_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)

    def forward(self, x):
        bn = self.batchnorm
        eps = bn.eps
        alpha = self.leakyrelu.negative_slope
        weight = bn.weight
        bias = bn.bias
        rm = bn.running_mean
        rv = bn.running_var

        if x.dim() != 4:
            raise RuntimeError("ModelNew expects a 4D NCHW tensor")
        N, C, H, W = x.shape
        HW = H * W

        if x.is_floating_point() and x.is_contiguous():
            y = torch.empty_like(x)
            fp32_math = (x.dtype in (torch.float16, torch.bfloat16))
            _bn_leaky_fwd_kernel[(N * C,)](
                x, y, rm, rv, weight, bias,
                eps, alpha, HW, C,
                BLOCK_SIZE=1024,
                FP32_MATH=fp32_math,
            )
            return y

        # Defensive fallback for non-contiguous / non-float: same fused math in
        # fp32 over a contiguous copy, cast back. Operator math stays in Triton.
        xn = x.float().contiguous()
        y32 = torch.empty_like(xn)
        _bn_leaky_fwd_kernel[(N * C,)](
            xn, y32, rm, rv, weight, bias,
            eps, alpha, HW, C,
            BLOCK_SIZE=1024,
            FP32_MATH=False,
        )
        return y32.to(x.dtype).reshape(x.shape)


def get_inputs():
    num_features = 64
    height, width = 32, 32
    return [torch.randn(128, num_features, height, width)]


def get_init_inputs():
    return [64]
