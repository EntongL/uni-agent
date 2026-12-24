import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_logsoftmax_row_kernel(x_ptr, y_ptr, C, block_size: tl.constexpr):
    """Fused silu(x) -> log_softmax(dim=1) over one [C] row per program.

    All fp32 (BiSheng NPU rejects vector float->double casts).
        s  = x * sigmoid(x)                       == silu(x)  [sigmoid(x)=1/(1+exp(-x))]
        m  = max(s)
        z  = sum(exp(s - m))
        out = s - m - log(z)                      == log_softmax(s, dim=1)
    log(z) via log2-sumexp + log2e keeps a single fp32 exp and one fp32 log2.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, block_size)
    mask = offs < C
    xb = tl.load(x_ptr + row * C + offs, mask=mask, other=0.0).to(tl.float32)

    # SiLU in fp32, sigmoid form (identical expression to silu(x)=x/(1+exp(-x)))
    negexp = tl.exp(-xb)
    silu = xb * (1.0 / (1.0 + negexp))

    # numerically stable log-softmax along the row (dim=1)
    m = tl.max(tl.where(mask, silu, float("-inf")), axis=0)
    e = tl.exp(silu - m)
    z = tl.sum(tl.where(mask, e, 0.0), axis=0)
    out = silu - m - (tl.log2(z) * 1.4426950408889634)

    tl.store(y_ptr + row * C + offs, out.to(y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            row0 = x.unsqueeze(0)
        else:
            row0 = x.reshape(-1, x.shape[-1])
        R, C = row0.shape
        y = torch.empty_like(x)
        yv = y.reshape(-1, C) if x.dim() > 1 else y

        BLOCK = triton.next_power_of_2(C)
        _silu_logsoftmax_row_kernel[(R,)](row0, yv, C, block_size=BLOCK)
        return y
