import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT,
                         n_outer, C, n_inner,
                         BLOCK_C: tl.constexpr, BLOCK_I: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_i = tl.program_id(2)

    c_base = pid_c * BLOCK_C
    i_base = pid_i * BLOCK_I

    c_off = c_base + tl.arange(0, BLOCK_C)
    i_off = i_base + tl.arange(0, BLOCK_I)
    c_mask = c_off < C
    i_mask = i_off < n_inner
    mask = c_mask[:, None] & i_mask[None, :]

    base = (pid_o * C + c_off)[:, None] * n_inner + i_off[None, :]
    x = tl.load(X + base, mask=mask, other=0.0).to(tl.float32)
    ex = tl.exp(2.0 * x)
    t = (ex - 1.0) / (ex + 1.0)

    row_max = tl.max(t, 1)
    exp = tl.exp(t - row_max[:, None])
    denom = tl.sum(exp, 1)
    sm = exp / denom[:, None]

    tl.store(OUT + base, sm.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n_outer = shape[0]
        C = shape[1]
        n_inner = x.numel() // (n_outer * C)
        x2 = x.view(n_outer * C, n_inner)
        out = torch.empty_like(x2)

        BLOCK_C = 16
        BLOCK_I = 128
        grid = (triton.cdiv(C, BLOCK_C), n_outer, triton.cdiv(n_inner, BLOCK_I))
        _tanh_softmax_kernel[grid](x2, out, n_outer, C, n_inner,
                                   BLOCK_C=BLOCK_C, BLOCK_I=BLOCK_I)
        return out.view(shape)
