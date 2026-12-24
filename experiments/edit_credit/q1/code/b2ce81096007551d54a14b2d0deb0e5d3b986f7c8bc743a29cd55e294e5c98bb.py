import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_selu_kernel(x_ptr, out_ptr, in_features, out_features,
                          BLOCK_I: tl.constexpr, BLOCK_O: tl.constexpr):
    row = tl.program_id(0)
    col_block = tl.program_id(1)

    i_off = tl.arange(0, BLOCK_I)
    x = tl.load(x_ptr + row * in_features + i_off,
                mask=i_off < in_features, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, axis=0)
    s = e / e_sum

    # SELU: scale * tanh(alpha * (x - 1)) * x  for x > 0
    #      scale * alpha * exp(x - 1)          for x <= 0
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    pos = tl.where(s > 0, scale * tl.math.tanh(alpha * (s - 1)) * s,
                   scale * alpha * tl.exp(s - 1))

    o_off = col_block * BLOCK_O + tl.arange(0, BLOCK_O)
    tl.store(out_ptr + row * out_features + o_off, pos,
             mask=o_off < out_features)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.out_features),
                          device=x.device, dtype=x.dtype)
        grid = (x.shape[0], triton.cdiv(self.out_features, 128))
        _softmax_selu_kernel[grid](
            x, out, self.in_features, self.out_features,
            BLOCK_I=triton.next_power_of_2(self.in_features),
            BLOCK_O=128,
        )
        return out
