import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, seq_len, BLOCK: tl.constexpr):
    # x shape: (batch, seq_len)
    # mish(x) = x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))
    # avg_pool1d kernel_size=2, stride=2: out[i] = (mish(x[2i]) + mish(x[2i+1])) / 2
    pid = tl.program_id(0)
    # Each program handles one batch row's pair
    # Total pairs per row = seq_len // 2
    pairs_per_row = seq_len // 2
    # Grid: batch * pairs_per_row / BLOCK_PAIRS
    # Simplify: each program handles BLOCK pairs from a specific batch row
    batch = pid // (pairs_per_row // BLOCK)
    pair_offset = (pid % (pairs_per_row // BLOCK)) * BLOCK
    pair_idx = pair_offset + tl.arange(0, BLOCK)
    # Load x[2*pair_idx] and x[2*pair_idx + 1]
    idx0 = 2 * pair_idx
    idx1 = 2 * pair_idx + 1
    x0 = tl.load(x_ptr + batch * seq_len + idx0)
    x1 = tl.load(x_ptr + batch * seq_len + idx1)
    # mish
    m0 = x0 * tl.math.tanh(tl.math.log(1.0 + tl.math.exp(x0)))
    m1 = x1 * tl.math.tanh(tl.math.log(1.0 + tl.math.exp(x1)))
    result = (m0 + m1) / 2.0
    tl.store(out_ptr + batch * (seq_len // 2) + pair_idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, seq_len = x.shape
        out = torch.empty((batch, seq_len // 2), dtype=x.dtype, device=x.device)
        BLOCK = 128
        pairs_per_row = seq_len // 2
        programs_per_row = pairs_per_row // BLOCK
        grid = (batch * programs_per_row,)
        _mish_avgpool1d_kernel[grid](x, out, seq_len, BLOCK=BLOCK)
        return out
