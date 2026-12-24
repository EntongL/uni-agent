import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                         n_rows, in_size, out_size,
                         BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    row = tl.program_id(0)
    out_col = tl.program_id(1)
    if row >= n_rows:
        return
    oc0 = out_col * BLOCK_OUT
    cols_out = oc0 + tl.arange(0, BLOCK_OUT)
    mask_out = cols_out < out_size
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for i in range(0, in_size, BLOCK_IN):
        cols = i + tl.arange(0, BLOCK_IN)
        mask_in = cols < in_size
        x_tile = tl.load(x_ptr + row * in_size + cols, mask=mask_in, other=0.0)
        w_tile = tl.load(w_ptr + cols_out[:, None] * in_size + cols[None, :], mask=mask_out[:, None] & mask_in[None, :], other=0.0)
        acc += tl.sum(x_tile[None, :] * w_tile, axis=1)
    bias = tl.load(b_ptr + cols_out, mask=mask_out, other=0.0)
    res = acc + bias
    res = tl.maximum(res, 0.0)
    tl.store(out_ptr + row * out_size + cols_out, res, mask=mask_out)


@triton.jit
def _softmax_hardtanh_kernel(x_ptr, out_ptr, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    e = tl.minimum(tl.maximum(e, -1.0), 1.0)
    tl.store(out_ptr + row * width + cols, e, mask=mask)


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   n_rows, in_size, out_size,
                   BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    row = tl.program_id(0)
    out_col = tl.program_id(1)
    if row >= n_rows:
        return
    oc0 = out_col * BLOCK_OUT
    cols_out = oc0 + tl.arange(0, BLOCK_OUT)
    mask_out = cols_out < out_size
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for i in range(0, in_size, BLOCK_IN):
        cols = i + tl.arange(0, BLOCK_IN)
        mask_in = cols < in_size
        x_tile = tl.load(x_ptr + row * in_size + cols, mask=mask_in, other=0.0)
        w_tile = tl.load(w_ptr + cols_out[:, None] * in_size + cols[None, :], mask=mask_out[:, None] & mask_in[None, :], other=0.0)
        acc += tl.sum(x_tile[None, :] * w_tile, axis=1)
    bias = tl.load(b_ptr + cols_out, mask=mask_out, other=0.0)
    res = acc + bias
    tl.store(out_ptr + row * out_size + cols_out, res, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        n_rows = x.shape[0]
        dev = x.device
        h1 = torch.empty((n_rows, self.hidden_size), device=dev, dtype=torch.float32)
        after_sm = torch.empty((n_rows, self.hidden_size), device=dev, dtype=torch.float32)
        out = torch.empty((n_rows, self.num_classes), device=dev, dtype=torch.float32)

        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        # fc1 + relu: hidden_size=500, in_size=784
        grid1 = (n_rows, (self.hidden_size + 127) // 128)
        _linear_relu_kernel[grid1](
            x, w1, b1, h1,
            n_rows, self.input_size, self.hidden_size,
            BLOCK_IN=128, BLOCK_OUT=128,
        )

        # softmax + hardtanh along dim=1 (width = hidden_size=500)
        grid2 = (n_rows,)
        _softmax_hardtanh_kernel[grid2](
            h1, after_sm, self.hidden_size, BLOCK=512,
        )

        # fc2: num_classes=10, in_size=500
        grid3 = (n_rows, (self.num_classes + 15) // 16)
        _linear_kernel[grid3](
            after_sm, w2, b2, out,
            n_rows, self.hidden_size, self.num_classes,
            BLOCK_IN=128, BLOCK_OUT=16,
        )

        return out
