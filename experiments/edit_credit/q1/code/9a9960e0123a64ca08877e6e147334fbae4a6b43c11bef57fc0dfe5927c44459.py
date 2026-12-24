import torch
import torch.nn as nn
import triton
import triton.language as tl


def _pick_acos():
    if hasattr(tl, "acos"):
        return tl.acos
    if hasattr(tl, "math") and hasattr(tl.math, "acos"):
        return tl.math.acos
    if hasattr(tl, "extra") and hasattr(tl.extra, "libdevice") and hasattr(tl.extra.libdevice, "acos"):
        return tl.extra.libdevice.acos
    if hasattr(tl, "libdevice") and hasattr(tl.libdevice, "acos"):
        return tl.libdevice.acos
    return None


_ACOS_FN = _pick_acos()


def _call_acos(x, fn):
    return fn(x)


@triton.jit
def _acos_triu_kernel(X, Y, B, M, N, stride_xb, stride_mb, stride_xc,
                      stride_yb, stride_mb2, stride_yc, BM: tl.constexpr, BN: tl.constexpr,
                      _ACOS_FN=_ACOS_FN):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    r = tl.arange(0, BM)
    c = tl.arange(0, BN)
    base_m = pid_m * BM
    base_n = pid_n * BN
    rm = base_m + r
    cn = base_n + c
    keep = rm[:, None] <= cn[None, :]
    zeros = tl.zeros((BM, BN), dtype=tl.float32)

    for z in tl.range(0, B):
        off_x = z * stride_xb + rm[:, None] * stride_mb + cn[None, :] * stride_xc
        xv = tl.load(X + off_x)
        yv = _call_acos(xv, _ACOS_FN)
        yv = tl.where(keep, yv, zeros)
        off_y = z * stride_yb + rm[:, None] * stride_mb2 + cn[None, :] * stride_yc
        tl.store(Y + off_y, yv)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, M, N = x.shape
        out = torch.empty_like(x)
        BM = min(triton.next_power_of_2(M), 128)
        BN = min(triton.next_power_of_2(N), 128)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _acos_triu_kernel[grid](
            x, out, B, M, N,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BM=BM, BN=BN,
        )
        return out
