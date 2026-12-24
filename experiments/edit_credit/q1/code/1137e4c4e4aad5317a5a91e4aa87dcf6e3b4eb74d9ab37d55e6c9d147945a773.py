import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    n_rows, in_dim, out_dim,
    BLK_IN: tl.constexpr, BLK_OUT: tl.constexpr,
):
    row = tl.program_id(0)
    out_off = tl.program_id(1) * BLK_OUT
    acc = tl.zeros((BLK_OUT,), dtype=tl.float32)
    for k0 in range(0, in_dim, BLK_IN):
        k = k0 + tl.arange(0, BLK_IN)
        kmask = k < in_dim
        x = tl.load(x_ptr + row * in_dim + k, mask=kmask, other=0.0)
        # w is [out_dim, in_dim]; load column block for out rows
        w = tl.load(w_ptr + (out_off + tl.arange(0, BLK_OUT))[:, None] * in_dim + k[None, :],
                    mask=kmask[None, :], other=0.0)
        acc += tl.sum(w * x[None, :], axis=1)
    bias = tl.load(b_ptr + out_off + tl.arange(0, BLK_OUT))
    y = acc + bias
    y = tl.maximum(y, 0.0)  # relu
    tl.store(out_ptr + row * out_dim + out_off + tl.arange(0, BLK_OUT), y)


@triton.jit
def _softmax_hardtanh_kernel(
    h_ptr, out_ptr, out_dim,
    BLK: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLK)
    mask = idx < out_dim
    v = tl.load(h_ptr + row * out_dim + idx, mask=mask, other=float('-inf'))
    v = v - tl.max(v, axis=0)
    e = tl.exp(v)
    s = tl.sum(e, axis=0)
    y = e / s
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)  # hardtanh
    tl.store(out_ptr + row * out_dim + idx, y, mask=mask)


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_dim, out_dim,
    BLK_IN: tl.constexpr, BLK_OUT: tl.constexpr,
):
    row = tl.program_id(0)
    out_off = tl.program_id(1) * BLK_OUT
    acc = tl.zeros((BLK_OUT,), dtype=tl.float32)
    for k0 in range(0, in_dim, BLK_IN):
        k = k0 + tl.arange(0, BLK_IN)
        kmask = k < in_dim
        x = tl.load(x_ptr + row * in_dim + k, mask=kmask, other=0.0)
        w = tl.load(w_ptr + (out_off + tl.arange(0, BLK_OUT))[:, None] * in_dim + k[None, :],
                    mask=kmask[None, :], other=0.0)
        acc += tl.sum(w * x[None, :], axis=1)
    bias = tl.load(b_ptr + out_off + tl.arange(0, BLK_OUT))
    y = acc + bias
    tl.store(out_ptr + row * out_dim + out_off + tl.arange(0, BLK_OUT), y)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        n_rows = x.shape[0]
        h = torch.empty((n_rows, self.hidden_size), dtype=torch.float32, device=x.device)
        m = torch.empty((n_rows, self.hidden_size), dtype=torch.float32, device=x.device)
        out = torch.empty((n_rows, self.num_classes), dtype=torch.float32, device=x.device)

        BLK_OUT1 = 64
        BLK_IN1 = 64
        grid1 = (n_rows, self.hidden_size // BLK_OUT1)
        _linear_relu_kernel[grid1](x, w1, b1, h, n_rows, self.input_size, self.hidden_size,
                                   BLK_IN=BLK_IN1, BLK_OUT=BLK_OUT1)

        BLK_S = 512
        _softmax_hardtanh_kernel[(n_rows,)](h, m, self.hidden_size, BLK=BLK_S)

        BLK_OUT2 = 16
        BLK_IN2 = 64
        grid2 = (n_rows, self.num_classes // BLK_OUT2)
        _linear_kernel[grid2](m, w2, b2, out, self.hidden_size, self.num_classes,
                              BLK_IN=BLK_IN2, BLK_OUT=BLK_OUT2)
        return out
