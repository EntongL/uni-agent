import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(X, Y, B, M, N, stride_xb, stride_mb, stride_xc,
                      stride_yb, stride_mb2, stride_yc, BM: tl.constexpr, BN: tl.constexpr):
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

        # native acos identity: acos(r)=2*atan2(sqrt(1-r^2), r). sqrt(1-r^2)=exp(0.5*ln(1-r^2));
        # ln(1-r^2)=-2*ln(x)+ln(1-x) (x=0.5*(1-r)); r=2*exp(0.5*ln(x)).  =>  acos=2*atan2(sqrt(exp(-L)),exp(0.5*ln x)).
        xh = 0.5 * (1.0 - xv)
        ln_x = tl.log(xh)
        ln_1mx = tl.log(1.0 - xh)
        L = -2.0 * ln_x + ln_1mx
        s1 = tl.sqrt(tl.exp(-L))
        s2 = tl.exp(0.5 * ln_x)

        val = 2.0 * tl.atan2(s1, s2)
        val = tl.where(keep, val, zeros)

        off_y = z * stride_yb + rm[:, None] * stride_mb2 + cn[None, :] * stride_yc
        tl.store(Y + off_y, val)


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
