import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    input_size,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    offs = tl.arange(0, BLOCK)
    mask = offs < input_size
    x = tl.load(x_ptr + row * input_size + offs, mask=mask, other=float("-inf"))

    # Compute log-softmax in float64 for accuracy, then cast down.
    x64 = x.to(tl.float64)
    x_max = tl.max(x64, axis=0)
    x_shifted = x64 - x_max
    sum_exp = tl.sum(tl.exp(x_shifted), axis=0)
    log_softmax = x_shifted - tl.log(sum_exp)

    z = log_softmax.to(tl.float32)
    # tanh(z) = (e^{2z} - 1) / (e^{2z} + 1)
    e2z = tl.exp(2.0 * z)
    result = (e2z - 1.0) / (e2z + 1.0)

    tl.store(out_ptr + row * input_size + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        orig_shape = x.shape
        x = x.reshape(-1, self.input_size)
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        grid = (n_rows,)
        _logsoftmax_tanh_kernel[grid](
            x,
            out,
            n_rows,
            self.input_size,
            BLOCK=triton.next_power_of_2(self.input_size),
            num_warps=4,
        )
        return out.reshape(orig_shape)
