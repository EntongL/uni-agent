import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   input_size, hidden_size,
                   BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    row = tl.program_id(0)
    # Load x row as [1, BLOCK_IN]
    x_cols = tl.arange(0, BLOCK_IN)
    x_mask = x_cols < input_size
    x = tl.load(x_ptr + row * input_size + x_cols, mask=x_mask, other=0.0)
    x = tl.reshape(x, (1, BLOCK_IN))

    # Load W: [BLOCK_OUT, BLOCK_IN]
    out_cols = tl.arange(0, BLOCK_OUT)
    out_mask = out_cols < hidden_size
    w = tl.load(w_ptr + out_cols[:, None] * input_size + x_cols[None, :],
                mask=out_mask[:, None] & x_mask[None, :], other=0.0)
    # y = x @ W^T -> [1, BLOCK_OUT]
    y = tl.dot(x, tl.trans(w))  # [1, BLOCK_IN] @ [BLOCK_IN, BLOCK_OUT] -> [1, BLOCK_OUT]
    y = tl.reshape(y, (BLOCK_OUT,))
    b = tl.load(b_ptr + out_cols, mask=out_mask, other=0.0)
    y = y + b

    # log_softmax over hidden_size dim
    max_y = tl.max(y, axis=0)
    exp_y = tl.exp(y - max_y)
    sum_exp = tl.sum(exp_y, axis=0)
    log_softmax = y - max_y - tl.log(sum_exp)

    # sigmoid
    sigmoid_val = tl.sigmoid(log_softmax)
    # hardsigmoid: clamp(x/6 + 0.5, 0, 1)
    hardsigmoid = tl.minimum(tl.maximum(sigmoid_val / 6.0 + 0.5, 0.0), 1.0)

    tl.store(out_ptr + row * hidden_size + out_cols, hardsigmoid, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.hidden_size), device=x.device, dtype=x.dtype)
        BLOCK_IN = 1024
        BLOCK_OUT = 512
        grid = (x.shape[0],)
        _fused_kernel[(grid,)](
            x, self.fc1.weight, self.fc1.bias, out,
            self.input_size, self.hidden_size,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out
