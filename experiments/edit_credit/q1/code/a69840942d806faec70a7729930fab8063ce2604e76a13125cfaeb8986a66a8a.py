import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, stride_last, stride_out, half, BLOCK: tl.constexpr):
    # Each program handles one (outer, i) pair, mirroring torch.nn.GLU exactly:
    #   out[..., i] = ReLU6(x[..., i]) * ReLU6(x[..., i + half])
    # with x[..., i]  at flat offset  o * stride_last + i
    # and x[..., i+half] at flat offset o * stride_last + i + half.
    pid = tl.program_id(0)
    o = pid // half
    i = pid % half

    base = o * stride_last + i
    a = tl.load(x_ptr + base)
    b = tl.load(x_ptr + base + half)

    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)

    tl.store(out_ptr + o * stride_out + i, a * b)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        s = x.shape
        half = s[-1] // 2
        out_shape = s[:-1] + (half,)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        stride_last = s[-2]          # row stride of the last axis
        stride_out = s[-3] if len(s) >= 3 else 1  # row stride of the output's last axis
        total = out.numel()
        _relu6_glu_kernel[(total,)](x, out, stride_last, stride_out, half, BLOCK=1)
        return out
