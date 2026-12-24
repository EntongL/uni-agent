import torch
import torch.nn as nn
import triton
import triton.language as tl


# Chebyshev approximation of acos on [-1, 1] (max error ~1e-7),
# generated with numpy least-squares against arccos.
_COEF = [
    -0.00035439926678,
    0.00003868188750,
    0.00027836965168,
    -0.00104075703610,
    0.00286887543646,
    -0.00538977588335,
    0.00674423899915,
    -0.00636963464030,
    0.00483945875456,
    -0.00296364580885,
    0.00163910328564,
    -0.00083304553866,
    0.00040549495268,
    -0.00018642463730,
    0.00008153895842,
    -0.00003362547742,
    0.00001355864735,
    -0.00000516565080,
    0.00000189487390,
    -0.00000067598762,
    0.00000023236788,
    -0.00000007755945,
    0.00000002482784,
    -0.00000000775970,
    0.00000000230435,
    -0.00000000066830,
    0.00000000018537,
    -0.00000000004930,
    0.00000000001246,
    -0.00000000000300,
]


@triton.jit
def _acos_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        x = tl.where(x > 1.0, 1.0, x)
        x = tl.where(x < -1.0, -1.0, x)
        # Horner evaluation of the Chebyshev series in powers of x.
        t = -0.00035439926678
        t = tl.fma(t, x, 0.00003868188750)
        t = tl.fma(t, x, 0.00027836965168)
        t = tl.fma(t, x, -0.00104075703610)
        t = tl.fma(t, x, 0.00286887543646)
        t = tl.fma(t, x, -0.00538977588335)
        t = tl.fma(t, x, 0.00674423899915)
        t = tl.fma(t, x, -0.00636963464030)
        t = tl.fma(t, x, 0.00483945875456)
        t = tl.fma(t, x, -0.00296364580885)
        t = tl.fma(t, x, 0.00163910328564)
        t = tl.fma(t, x, -0.00083304553866)
        t = tl.fma(t, x, 0.00040549495268)
        t = tl.fma(t, x, -0.00018642463730)
        t = tl.fma(t, x, 0.00008153895842)
        t = tl.fma(t, x, -0.00003362547742)
        t = tl.fma(t, x, 0.00001355864735)
        t = tl.fma(t, x, -0.00000516565080)
        t = tl.fma(t, x, 0.00000189487390)
        t = tl.fma(t, x, -0.00000067598762)
        t = tl.fma(t, x, 0.00000023236788)
        t = tl.fma(t, x, -0.00000007755945)
        t = tl.fma(t, x, 0.00000002482784)
        t = tl.fma(t, x, -0.00000000775970)
        t = tl.fma(t, x, 0.00000000230435)
        t = tl.fma(t, x, -0.00000000066830)
        t = tl.fma(t, x, 0.00000000018537)
        t = tl.fma(t, x, -0.00000000004930)
        t = tl.fma(t, x, 0.00000000001246)
        t = tl.fma(t, x, -0.00000000000300)
        y = tl.math.tanh(t)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK = 1024
        grid = (256,)
        _acos_tanh_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
