import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_f32(x):
    # exp(x) evaluated in float64 (correctly rounded to fp32 on store).
    LOG2E: tl.constexpr = 1.4426950408889634
    y = x.to(tl.float64)
    k = tl.math.floor(y * LOG2E + 0.5)
    r = y * LOG2E - k
    # Polynomial for exp(r) on r in [-0.5, 0.5], Horner form.
    p = -2.2543879789224912e-9
    p = p * r + 1.1108954793443358e-8
    p = p * r - 5.3952624434775820e-8
    p = p * r + 2.4875631249424188e-7
    p = p * r - 1.0605438665422016e-6
    p = p * r + 4.1091192046340327e-6
    p = p * r - 1.4450803490297046e-5
    p = p * r + 4.8100539731189877e-5
    p = p * r - 1.5517050839459338e-4
    p = p * r + 4.9305385834996253e-4
    p = p * r - 1.5800140563862432e-3
    p = p * r + 4.9305393637319638e-3
    p = p * r - 0.015800176275388327
    p = p * r + 0.049305486939084333
    p = p * r - 0.16666666642500056
    p = p * r + 0.5
    p = p * r + 1.0
    return (p * tl.math.exp2(k)).to(tl.float32)


@triton.jit
def _softmax_where_kernel(
    x_ptr,
    out_ptr,
    temperature,
    threshold,
    N,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    x = x * (1.0 / temperature)
    x = x - tl.max(x, axis=0)
    exp = _exp_f32(x)
    sum_exp = tl.sum(exp, axis=0)
    sm = exp * (1.0 / sum_exp)
    out = tl.where(sm > threshold, sm, 0.0)
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold, temperature):
        super(ModelNew, self).__init__()
        self.softmax = nn.Softmax(dim=1)
        self.temperature = temperature
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = triton.next_power_of_2(N)
        _softmax_where_kernel[(M,)](
            x,
            out,
            self.temperature,
            self.threshold,
            N,
            BLOCK=BLOCK,
        )
        return out
