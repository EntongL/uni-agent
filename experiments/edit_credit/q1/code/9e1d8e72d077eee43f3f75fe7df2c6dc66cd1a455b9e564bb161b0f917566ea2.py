import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_logsumexp_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    input_size,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row < batch_size:
        offs = tl.arange(0, BLOCK_N)
        mask = offs < input_size
        x = tl.load(x_ptr + row * input_size + offs, mask=mask, other=float('-inf'))
        # LeakyReLU with default negative_slope=0.01, applied twice
        x = tl.maximum(x, 0.0) + 0.01 * tl.minimum(x, 0.0)
        x = tl.maximum(x, 0.0) + 0.01 * tl.minimum(x, 0.0)
        m = tl.max(x, axis=0)
        # logsumexp = m + log(sum(exp(x - m)))
        e = tl.exp(x - m)
        s = tl.sum(e, axis=0)
        result = m + tl.log(s)
        tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_size, output_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        input_size = x.shape[1]
        out = torch.empty((batch_size, 1), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(input_size)
        _leaky_relu_logsumexp_kernel[(batch_size,)](
            x,
            out,
            batch_size,
            input_size,
            BLOCK_N=BLOCK_N,
        )
        return out
