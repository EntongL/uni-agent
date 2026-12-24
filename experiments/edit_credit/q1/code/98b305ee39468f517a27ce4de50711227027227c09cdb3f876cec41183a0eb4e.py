import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_selu_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    mask = off < n_cols
    x = tl.load(x_ptr + row * n_cols + off, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = e / tl.sum(e, axis=0)

    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    pos = tl.where(s > 0, scale * tl.math.tanh(alpha * (s - 1)) * s,
                   scale * alpha * tl.exp(s - 1))

    tl.store(out_ptr + row * n_cols + off, pos, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_cols = x.shape[1]
        grid = (x.shape[0],)
        _softmax_selu_kernel[grid](
            x, out, n_cols,
            BLOCK=triton.next_power_of_2(n_cols),
        )
        return out
