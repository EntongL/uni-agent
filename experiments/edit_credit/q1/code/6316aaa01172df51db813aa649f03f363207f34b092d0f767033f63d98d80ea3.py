import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    X, Other, Out, weight, bias, running_mean, running_var,
    total_elems, eps,
    BLOCK: tl.constexpr,
):
    # Compute batchnorm (eval mode with running stats) then bitwise_xor with other
    # bn(x) = (x - running_mean) / sqrt(running_var + eps) * weight + bias
    # out = (int(bn(x)) ^ int(other)).float()
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = total_elems // num_progs
    start = pid * stride
    end = start + stride
    if pid == num_progs - 1:
        end = total_elems
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        xv = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        ov = tl.load(Other + idx, mask=mask, other=0.0)
        # channel index for this element: idx // (H*W)
        # We need per-channel weight, bias, running_mean, running_var
        # total_elems = N*C*H*W, channel = (idx // (H*W)) % C
        # But we don't have C, H, W here. Let's pass them.
        # Actually, let's just load the full vectors and index.
        # Simpler: pass C, HW and compute channel index.
        pass  # placeholder - will rewrite


@triton.jit
def _bn_xor_kernel_v2(
    X, Other, Out, weight, bias, running_mean, running_var,
    C, HW, total_elems, eps,
    BLOCK: tl.constexpr,
):
    # Compute batchnorm (eval mode with running stats) then bitwise_xor with other
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = total_elems // num_progs
    start = pid * stride
    end = start + stride
    if pid == num_progs - 1:
        end = total_elems
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        xv = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        ov = tl.load(Other + idx, mask=mask, other=0.0)
        # channel index: (idx // HW) % C
        ch = (idx // HW) % C
        w = tl.load(weight + ch, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias + ch, mask=mask, other=0.0).to(tl.float32)
        rm = tl.load(running_mean + ch, mask=mask, other=0.0).to(tl.float32)
        rv = tl.load(running_var + ch, mask=mask, other=1.0).to(tl.float32)
        # bn = (x - rm) / sqrt(rv + eps) * w + b
        # PyTorch computes: x * (w / sqrt(rv + eps)) + (b - rm * w / sqrt(rv + eps))
        # To match exactly, use the same formulation as PyTorch:
        # scale = w / sqrt(rv + eps)
        # shift = b - rm * scale
        # result = x * scale + shift
        scale = w / tl.sqrt(rv + eps)
        shift = b - rm * scale
        yv = xv * scale + shift
        yi = yv.to(tl.int32)
        oi = ov.to(tl.int32)
        xr = yi ^ oi
        tl.store(Out + idx, xr.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        hw = h * w
        total_elems = x.numel()
        other = self.other.contiguous()
        out = torch.empty_like(x)
        BLOCK = 8192
        grid = (256,)
        _bn_xor_kernel_v2[grid](
            x, other, out,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            c, hw, total_elems, self.batch_norm.eps,
            BLOCK=BLOCK,
        )
        return out
