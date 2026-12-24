import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_softmax_selu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                in_features, out_features,
                                BLOCK_I: tl.constexpr, BLOCK_O: tl.constexpr):
    row = tl.program_id(0)
    col_block = tl.program_id(1)

    # Linear: y = x @ W^T + b   (W is [out_features, in_features])
    i_off = tl.arange(0, BLOCK_I)
    x = tl.load(x_ptr + row * in_features + i_off,
                mask=i_off < in_features, other=0.0)

    o_off = col_block * BLOCK_O + tl.arange(0, BLOCK_O)
    o_mask = o_off < out_features
    acc = tl.zeros((BLOCK_O,), dtype=x.dtype)
    for i in range(0, in_features, BLOCK_I):
        i_idx = i + tl.arange(0, BLOCK_I)
        x_i = tl.load(x_ptr + row * in_features + i_idx,
                      mask=i_idx < in_features, other=0.0)
        w_i = tl.load(w_ptr + o_off[None, :] * in_features + i_idx[:, None],
                      mask=(i_idx < in_features)[:, None] & o_mask[None, :],
                      other=0.0)
        acc += tl.sum(w_i * x_i[:, None], axis=0)
    b = tl.load(b_ptr + o_off, mask=o_mask, other=0.0)
    y = acc + b

    # Softmax over the full out_features dim (this block covers a chunk).
    # Compute over this block's slice; out_features is a multiple of BLOCK_O
    # in the fixed grid, so a single col_block covers the whole row.
    y_max = tl.max(y, axis=0)
    e = tl.exp(y - y_max)
    e_sum = tl.sum(e, axis=0)
    s = e / e_sum

    # SELU
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    pos = tl.where(s > 0, scale * tl.math.tanh(alpha * (s - 1)) * s,
                   scale * alpha * tl.exp(s - 1))

    tl.store(out_ptr + row * out_features + o_off, pos, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        torch.manual_seed(0)
        self._w = None
        self._b = None

    def _params(self, device, dtype):
        if self._w is None or self._w.device != device:
            w = torch.randn(self.out_features, self.in_features,
                            device=device, dtype=dtype) * (self.in_features ** -0.5)
            b = torch.zeros(self.out_features, device=device, dtype=dtype)
            self._w = w
            self._b = b
        return self._w, self._b

    def forward(self, x):
        x = x.contiguous()
        w, b = self._params(x.device, x.dtype)
        out = torch.empty((x.shape[0], self.out_features),
                          device=x.device, dtype=x.dtype)
        grid = (x.shape[0], 1)
        _linear_softmax_selu_kernel[grid](
            x, w, b, out, self.in_features, self.out_features,
            BLOCK_I=triton.next_power_of_2(self.in_features),
            BLOCK_O=triton.next_power_of_2(self.out_features),
        )
        return out
