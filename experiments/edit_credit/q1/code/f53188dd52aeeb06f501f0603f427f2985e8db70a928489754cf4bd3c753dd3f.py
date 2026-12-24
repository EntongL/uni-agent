import torch
import torch.nn as nn
import triton
import triton.language as tl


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

    # Input is fp16; keep the row math in fp32 (like NPU softmax) for precision.
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    x = x / temperature

    # softmax along dim=1 (the row), fp32 accumulation
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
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
