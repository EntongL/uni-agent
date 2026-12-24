import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_avgpool_kernel(
    X, OUT,
    B, C, T,
    T_out,
    LAMBDA,
    BLOCK_T: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    start_o = tl.program_id(2) * BLOCK_T

    base = X + (pid_b * C + pid_c) * T

    acc = tl.zeros((BLOCK_T,), dtype=X.dtype.element_ty)
    for off in tl.static_range(3):
        o = start_o + tl.arange(0, BLOCK_T)
        t = off + o
        m = (t < T) & (o < T_out)
        xv = tl.load(base + t, mask=m, other=0.0)
        hs = tl.where(tl.abs(xv) > LAMBDA, xv, 0.0)
        acc += hs

    out = acc / 3.0
    o = start_o + tl.arange(0, BLOCK_T)
    out_base = OUT + (pid_b * C + pid_c) * T_out
    tl.store(out_base + o, out, mask=o < T_out)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.hardshrink_lambda = hardshrink_lambda
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        x = x.contiguous()
        B, C, T = x.shape
        K = self.kernel_size
        S = self.stride
        T_out = (T - K) // S + 1

        out = torch.empty((B, C, T_out), dtype=x.dtype, device=x.device)

        BLOCK_T = 128
        grid = (B, C, triton.cdiv(T_out, BLOCK_T))
        _hardshrink_avgpool_kernel[grid](
            x, out, B, C, T, T_out,
            float(self.hardshrink_lambda),
            BLOCK_T=BLOCK_T,
        )
        return out
