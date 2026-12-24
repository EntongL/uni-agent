import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_bmm_kernel(
    x_ptr, y_ptr, out_ptr,
    batch_size, input_size, hidden_size, seq_len,
    BLOCK_I: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    b = tl.program_id(0)
    i_off = tl.program_id(1) * BLOCK_I
    s_off = tl.program_id(2) * BLOCK_S

    i_idx = i_off + tl.arange(0, BLOCK_I)
    s_idx = s_off + tl.arange(0, BLOCK_S)

    i_mask = i_idx < input_size
    s_mask = s_idx < seq_len

    # x: [batch, input_size, hidden_size]
    # y: [batch, hidden_size, seq_len]
    # out[b, i, s] = sum_h tanh(x[b, i, h]) * y[b, h, s]
    acc = tl.zeros((BLOCK_I, BLOCK_S), dtype=tl.float32)
    for h in range(0, hidden_size):
        xv = tl.load(x_ptr + b * input_size * hidden_size + i_idx * hidden_size + h,
                     mask=i_mask, other=0.0)
        xv = tl.math.tanh(xv)
        yv = tl.load(y_ptr + b * hidden_size * seq_len + h * seq_len + s_idx,
                     mask=s_mask, other=0.0)
        acc += xv[:, None] * yv[None, :]

    out_off = b * input_size * seq_len + i_idx * seq_len + s_idx
    tl.store(out_ptr + out_off, acc, mask=i_mask[:, None] & s_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        batch_size = x.shape[0]
        input_size = x.shape[1]
        hidden_size = x.shape[2]
        seq_len = y.shape[2]
        out = torch.empty((batch_size, input_size, seq_len), dtype=x.dtype, device=x.device)
        BLOCK_I = 64
        BLOCK_S = 16
        grid = (batch_size, tl.cdiv(input_size, BLOCK_I), tl.cdiv(seq_len, BLOCK_S))
        _tanh_bmm_kernel[grid](
            x, y, out,
            batch_size, input_size, hidden_size, seq_len,
            BLOCK_I=BLOCK_I, BLOCK_S=BLOCK_S,
        )
        return out
