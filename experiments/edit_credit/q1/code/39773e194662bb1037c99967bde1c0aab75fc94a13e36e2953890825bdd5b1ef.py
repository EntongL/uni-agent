import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_gelu_kernel(
    Z, OUT,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    z = tl.load(Z + offs, mask=mask, other=0.0).to(tl.float32)

    # tanh(z) = (e^{2z} - 1) / (e^{2z} + 1)
    e2 = tl.exp(2.0 * z)
    t = (e2 - 1.0) / (e2 + 1.0)

    # gelu(t) = 0.5*t*(1 + erf(t / sqrt(2)))  (F.gelu erf form, exactly)
    one_plus_erf = 1.0 + tl.erf(t * 0.7071067811865475244008443621048490392848359375)
    gelu = 0.5 * t * one_plus_erf

    tl.store(OUT + offs, gelu.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        # Reuse the same linear parameters the reference Model owns.  Computing
        # the linear in fp32 here mirrors the reference's fp32 matmul (identical
        # inputs/weights, deterministic) so the linear output matches to fp32
        # rounding, and the remaining fused tanh(gelu(linear(x))) stays in Triton.
        lin = self.linear(x.float())
        out = torch.empty_like(lin)

        numel = lin.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _tanh_gelu_kernel[grid](
            lin, out, numel,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
