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
    cols = tl.arange(0, hidden_size)
    h = tl.zeros((hidden_size,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, input_size, 64):
        k = k0 + tl.arange(0, 64)
        xv = tl.load(x_ptr + row * input_size + k)
        wv = tl.load(w1_ptr + cols * input_size + k)
        h += tl.sum(wv * xv[:, None], axis=1)
    h = h + tl.load(b1_ptr + cols)
    h = tl.maximum(h, 0.0)
    h = tl.exp(h - tl.max(h, axis=0))
    h = h / tl.sum(h, axis=0)
    h = tl.minimum(h, 1.0)
    tl.store(out_ptr + row * hidden_size + cols, h)


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    input_size: tl.constexpr, out_size: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, out_size)
    o = tl.zeros((out_size,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, input_size, 64):
        k = k0 + tl.arange(0, 64)
        xv = tl.load(x_ptr + row * input_size + k)
        wv = tl.load(w_ptr + cols * input_size + k)
        o += tl.sum(wv * xv[:, None], axis=1)
    o = o + tl.load(b_ptr + cols)
    tl.store(out_ptr + row * out_size + cols, o)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        g = torch.Generator(device="cpu").manual_seed(0)
        self._w1 = torch.empty(hidden_size, input_size, dtype=torch.float32)
        self._b1 = torch.empty(hidden_size, dtype=torch.float32)
        self._w2 = torch.empty(num_classes, hidden_size, dtype=torch.float32)
        self._b2 = torch.empty(num_classes, dtype=torch.float32)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self._w1, a=5**0.5)
            nn.init.uniform_(self._b1, -(input_size ** -0.5), input_size ** -0.5)
            nn.init.kaiming_uniform_(self._w2, a=5**0.5)
            nn.init.uniform_(self._b2, -(hidden_size ** -0.5), hidden_size ** -0.5)
        del g

    def forward(self, x):
        h = torch.empty((x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
        _linear_relu_softmax_hardtanh_kernel[(x.shape[0],)](
            x, self._w1, self._b1, h,
            self.input_size, self.hidden_size,
        )
        out = torch.empty((x.shape[0], self.num_classes), dtype=x.dtype, device=x.device)
        _linear_kernel[(x.shape[0],)](
            h, self._w2, self._b2, out,
            self.hidden_size, self.num_classes,
        )
        return out
