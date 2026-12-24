import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_avgpool1d_kernel(x_ptr, out_ptr,
                         B, C, T, OUT_T, K,
                         stride_xb, stride_xc,
                         stride_ob, stride_oc,
                         LAMBDA, inv_K,
                         TILE_T: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    base_in = x_ptr + b * stride_xb + c
    base_out = out_ptr + b * stride_ob + c

    t0 = tl.arange(0, TILE_T)
    t1 = tl.arange(1, TILE_T + 1)
    t2 = tl.arange(2, TILE_T + 2)

    x0 = tl.load(base_in + t0)
    x1 = tl.load(base_in + t1)
    x2 = tl.load(base_in + t2)

    y0 = tl.where(tl.abs(x0) >= LAMBDA, x0, 0.0)
    y1 = tl.where(tl.abs(x1) >= LAMBDA, x1, 0.0)
    y2 = tl.where(tl.abs(x2) >= LAMBDA, x2, 0.0)

    acc = y0 + y1 + y2
    acc = tl.cumsum(acc, 0)
    s0 = acc
    s1 = acc - y0
    s2 = acc - y0 - y1

    o0 = s0 * inv_K
    o1 = (s1 - x2) * inv_K
    o2 = (s2 - x1 - x2) * inv_K

    o = tl.where(t0 == 0, o0, tl.where(t0 == 1, o1, o2))
    o = tl.where(t0 < OUT_T, o, 0.0)
    tl.store(base_out + t0, o)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        x = x.contiguous()
        B, C, T = x.shape
        K = self.kernel_size
        S = self.stride
        OUT_T = (T - K) // S + 1
        out = torch.empty((B, C, OUT_T), dtype=x.dtype, device=x.device)
        if B * C == 0 or OUT_T <= 0:
            return out

        TILE_T = triton.next_power_of_2(OUT_T)
        stride_xb = C * T
        stride_xc = T
        stride_ob = C * OUT_T
        stride_oc = OUT_T
        inv_K = 1.0 / float(K)

        _hs_avgpool1d_kernel[(B * C,)](
            x, out, B, C, T, OUT_T, K,
            stride_xb, stride_xc,
            stride_ob, stride_oc,
            self.lambd, inv_K,
            TILE_T,
        )
        return out
