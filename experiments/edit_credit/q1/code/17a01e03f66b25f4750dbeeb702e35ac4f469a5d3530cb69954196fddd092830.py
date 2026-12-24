import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, seq_len, total_out, BLOCK: tl.constexpr):
    # Flat approach: each program handles BLOCK output elements
    # x shape: (batch, seq_len), out shape: (batch, seq_len // 2)
    # total_out = batch * (seq_len // 2)
    pid = tl.program_id(0)
    out_len = seq_len // 2
    # Each program handles a contiguous chunk of BLOCK output elements
    # Map flat index to (batch, col)
    start = pid * BLOCK
    idx = start + tl.arange(0, BLOCK)
    mask = idx < total_out
    # Convert flat output index to (batch_idx, col_idx)
    batch_idx = idx // out_len
    col_idx = idx % out_len
    # Load x[batch_idx, 2*col_idx] and x[batch_idx, 2*col_idx + 1]
    x0 = tl.load(x_ptr + batch_idx * seq_len + 2 * col_idx, mask=mask, other=0.0)
    x1 = tl.load(x_ptr + batch_idx * seq_len + 2 * col_idx + 1, mask=mask, other=0.0)
    # mish activation: x * tanh(log(1 + exp(x)))
    log1pexp0 = tl.log(1.0 + tl.exp(x0))
    log1pexp1 = tl.log(1.0 + tl.exp(x1))
    # tanh(y) = (exp(2y) - 1) / (exp(2y) + 1)
    e2y0 = tl.exp(2.0 * log1pexp0)
    e2y1 = tl.exp(2.0 * log1pexp1)
    tanh0 = (e2y0 - 1.0) / (e2y0 + 1.0)
    tanh1 = (e2y1 - 1.0) / (e2y1 + 1.0)
    mish0 = x0 * tanh0
    mish1 = x1 * tanh1
    result = (mish0 + mish1) * 0.5
    tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, seq_len = x.shape
        out_len = seq_len // 2
        total_out = batch * out_len
        out = torch.empty((batch, out_len), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(total_out, BLOCK),)
        _mish_avgpool1d_kernel[grid](x, out, seq_len, total_out, BLOCK=BLOCK)
        return out
