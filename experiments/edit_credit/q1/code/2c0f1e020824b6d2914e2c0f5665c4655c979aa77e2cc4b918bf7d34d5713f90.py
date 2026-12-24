import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                  input_size, hidden_size,
                  BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr, BLOCK_S: tl.constexpr):
    row = tl.program_id(0)

    # Phase 1: compute y = x @ W^T + b, store to out_ptr temporarily
    for out_tile in range(0, hidden_size, BLOCK_OUT):
        out_cols = out_tile + tl.arange(0, BLOCK_OUT)
        out_mask = out_cols < hidden_size
        acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
        for in_start in range(0, input_size, BLOCK_IN):
            in_cols = in_start + tl.arange(0, BLOCK_IN)
            in_mask = in_cols < input_size
            x_chunk = tl.load(x_ptr + row * input_size + in_cols, mask=in_mask, other=0.0)
            w_chunk = tl.load(w_ptr + out_cols[:, None] * input_size + in_cols[None, :],
                              mask=out_mask[:, None] & in_mask[None, :], other=0.0)
            acc += tl.sum(x_chunk[None, :] * w_chunk, axis=1)
        b = tl.load(b_ptr + out_cols, mask=out_mask, other=0.0)
        y = acc + b
        tl.store(out_ptr + row * hidden_size + out_cols, y, mask=out_mask)

    # Phase 2: log_softmax + sigmoid + hardsigmoid
    cols = tl.arange(0, BLOCK_S)
    mask = cols < hidden_size
    y = tl.load(out_ptr + row * hidden_size + cols, mask=mask, other=float('-inf'))
    max_y = tl.max(y, axis=0)
    exp_y = tl.exp(y - max_y)
    sum_exp = tl.sum(exp_y, axis=0)
    log_softmax = y - max_y - tl.log(sum_exp)
    sigmoid_val = tl.sigmoid(log_softmax)
    hardsigmoid = tl.minimum(tl.maximum(sigmoid_val / 6.0 + 0.5, 0.0), 1.0)
    tl.store(out_ptr + row * hidden_size + cols, hardsigmoid, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.hidden_size), device=x.device, dtype=x.dtype)
        BLOCK_IN = 256
        BLOCK_OUT = 64
        BLOCK_S = 512
        grid = (x.shape[0],)
        _fused_kernel[(grid,)](
            x, self.fc1.weight, self.fc1.bias, out,
            self.input_size, self.hidden_size,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT, BLOCK_S=BLOCK_S,
        )
        return out
