import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   input_size, hidden_size,
                   BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    row = tl.program_id(0)
    out_col = tl.program_id(1) * BLOCK_OUT
    # load x row
    x = tl.load(x_ptr + row * input_size + tl.arange(0, BLOCK_IN))
    # compute y = x @ W^T + b for this block of outputs
    # W is [hidden_size, input_size], we need W[out_col:out_col+BLOCK_OUT, :]
    w = tl.load(w_ptr + (out_col + tl.arange(0, BLOCK_OUT)) * input_size
                + tl.arange(0, BLOCK_IN))
    y = tl.dot(x, tl.trans(w))  # [BLOCK_OUT]
    b = tl.load(b_ptr + out_col + tl.arange(0, BLOCK_OUT))
    y = y + b
    # log_softmax over full hidden_size dim -> need global max and sum
    # This requires the full row. Instead compute in a second pass.
    # For simplicity, do log_softmax in a separate kernel.
    tl.store(out_ptr + row * hidden_size + out_col + tl.arange(0, BLOCK_OUT), y)


@triton.jit
def _logsoftmax_sigmoid_hardsigmoid_kernel(y_ptr, out_ptr, hidden_size,
                                           BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load full row
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    y = tl.load(y_ptr + row * hidden_size + cols, mask=mask, other=float('-inf'))
    # log_softmax
    max_y = tl.max(y, axis=0)
    exp_y = tl.exp(y - max_y)
    sum_exp = tl.sum(exp_y, axis=0)
    log_softmax = y - max_y - tl.log(sum_exp)
    # sigmoid
    sigmoid = tl.sigmoid(log_softmax)
    # hardsigmoid: clamp(x/6 + 0.5, 0, 1)
    hardsigmoid = tl.minimum(tl.maximum(sigmoid / 6.0 + 0.5, 0.0), 1.0)
    tl.store(out_ptr + row * hidden_size + cols, hardsigmoid, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        y = torch.empty((x.shape[0], self.hidden_size), device=x.device, dtype=x.dtype)
        out = torch.empty_like(y)

        # First kernel: linear layer
        BLOCK_IN = 1024
        BLOCK_OUT = 64
        grid1 = (x.shape[0], self.hidden_size // BLOCK_OUT)
        _fused_kernel[(grid1,)](
            x, self.fc1.weight, self.fc1.bias, y,
            self.input_size, self.hidden_size,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )

        # Second kernel: log_softmax + sigmoid + hardsigmoid
        BLOCK = 1024
        grid2 = (x.shape[0],)
        _logsoftmax_sigmoid_hardsigmoid_kernel[(grid2,)](
            y, out, self.hidden_size,
            BLOCK=BLOCK,
        )
        return out
