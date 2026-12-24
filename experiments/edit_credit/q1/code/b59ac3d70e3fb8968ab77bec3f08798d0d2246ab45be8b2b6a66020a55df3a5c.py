import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_kernel(X, M, B, H, W, C, stride_b, stride_h, stride_w, stride_c):
    pid = tl.program_id(0)
    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W
    off0 = b * stride_b + h * stride_h + w * stride_w
    m = tl.full((), float("-inf"), dtype=X.dtype.element_ty)
    for c in tl.range(0, C):
        v = tl.load(X + off0 + c * stride_c)
        m = tl.maximum(m, v)
    tl.store(M + pid, m)


@triton.jit
def _mulmax_kernel(X, M, OUT, B, H, W, C, stride_b, stride_h, stride_w, stride_c):
    pid = tl.program_id(0)
    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W
    off0 = b * stride_b + h * stride_h + w * stride_w
    m = tl.load(M + pid)
    for c in tl.range(0, C):
        idx = off0 + c * stride_c
        x = tl.load(X + idx)
        tl.store(OUT + idx, x * m)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        B, H, W = x.shape[0], x.shape[self.dims + 1], x.shape[self.dims + 2]
        C = x.shape[self.dims]
        s_b, s_h, s_w, s_c = x.stride(0), x.stride(self.dims + 1), x.stride(self.dims + 2), x.stride(self.dims)
        sf = float(self.scaling_factor)
        M = torch.empty((B * H * W,), device=x.device, dtype=x.dtype)
        _max_kernel[(B * H * W,)](x, M, B, H, W, C, s_b, s_h, s_w, s_c)
        M = M * sf
        out = torch.empty_like(x)
        _mulmax_kernel[(B * H * W,)](x, M, out, B, H, W, C, s_b, s_h, s_w, s_c)
        return out
