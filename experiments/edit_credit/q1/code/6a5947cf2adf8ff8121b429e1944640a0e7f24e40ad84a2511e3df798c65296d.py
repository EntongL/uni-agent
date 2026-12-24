import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_softmax_hardtanh_kernel(
    x_ptr, w1_ptr, b1_ptr, out_ptr,
    input_size: tl.constexpr, hidden_size: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, 512)
    col_mask = cols < hidden_size
    h = tl.zeros((512,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, input_size, 64):
        k = k0 + tl.arange(0, 64)
        k_mask = k < input_size
        xv = tl.load(x_ptr + row * input_size + k, mask=k_mask, other=0.0)
        wv = tl.load(w1_ptr + cols * input_size + k,
                     mask=col_mask[:, None] & k_mask[None, :], other=0.0)
        h += tl.sum(wv * xv[:, None], axis=1)
    h += tl.load(b1_ptr + cols, mask=col_mask, other=0.0)
    h = tl.maximum(h, 0.0)
    h = tl.exp(h - tl.max(h, axis=0))
    h = h / tl.sum(h, axis=0)
    h = tl.minimum(h, 1.0)
    tl.store(out_ptr + row * hidden_size + cols, h, mask=col_mask)


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    input_size: tl.constexpr, out_size: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, 64)
    col_mask = cols < out_size
    o = tl.zeros((64,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, input_size, 64):
        k = k0 + tl.arange(0, 64)
        k_mask = k < input_size
        xv = tl.load(x_ptr + row * input_size + k, mask=k_mask, other=0.0)
        wv = tl.load(w_ptr + cols * input_size + k,
                     mask=col_mask[:, None] & k_mask[None, :], other=0.0)
        o += tl.sum(wv * xv[:, None], axis=1)
    o += tl.load(b_ptr + cols, mask=col_mask, other=0.0)
    tl.store(out_ptr + row * out_size + cols, o, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self._fc1 = nn.Linear(input_size, hidden_size)
        self._fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h = torch.empty((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
        _linear_relu_softmax_hardtanh_kernel[(x.shape[0],)](
            x, self._fc1.weight, self._fc1.bias, h,
            self.input_size, self.hidden_size,
        )
        out = torch.empty((x.shape[0], self.num_classes), dtype=x.dtype, device=x.device)
        _linear_kernel[(x.shape[0],)](
            h, self._fc2.weight, self._fc2.bias, out,
            self.hidden_size, self.num_classes,
        )
        return out
