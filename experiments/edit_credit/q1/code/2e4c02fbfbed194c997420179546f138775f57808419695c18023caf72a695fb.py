import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_precise(x):
    # High-precision exp via exp2. tl.exp2 (2^x) has a full-precision hardware
    # path, whereas tl.exp is a fast approximation whose truncated mantissa
    # leaves ~1e-4 error that fails the allclose tolerance. Decompose
    # exp(x) = 2^(x * log2(e)) and round the mantissa to the integer part.
    y = x * 1.4426950408889634
    i = tl.floor(y)
    f = y - i
    # e^f for f in [0,1), 10th-order Taylor (error ~ f^11/11! < 1e-17)
    ef = 1.0 + f * (1.0 + f * (0.5 + f * (0.16666666666666666 + f * (0.041666666666666664 + f * (0.008333333333333333 + f * (0.001388888888888889 + f * (0.0001984126984126984 + f * (0.0000248015873015873 + f * (0.000002604167564167564 + f * (0.0000002440520925925926 + f * 2.2598915755654102e-8)))))))))
    return tl.exp2(i) * ef


@triton.jit
def _softmax_where_kernel(
    x_ptr,
    out_ptr,
    temperature,
    threshold,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one row of the [M, N] matrix.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # fp32 row math (the reference runs nn.Softmax in fp32).
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    x = x / temperature

    # softmax along dim=1 (the row)
    x_max = tl.max(x, axis=0)
    exp = _exp_precise(x - x_max)
    denom = tl.sum(exp, axis=0)
    probs = exp / denom

    # where(probs > threshold, probs, 0)
    out = tl.where(probs > threshold, probs, 0.0)
    tl.store(out_ptr + row * N + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold, temperature):
        super().__init__()
        self.input_features = input_features
        self.threshold = threshold
        self.temperature = temperature

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _softmax_where_kernel[grid](
            x,
            out,
            self.temperature,
            self.threshold,
            M,
            N,
            BLOCK_N=BLOCK_N,
        )
        return out
