import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_selu_kernel(x_ptr, out_ptr, in_features, out_features,
                         BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)

    x = tl.load(x_ptr + row * in_features + tl.arange(0, BLOCK_IN))
    x_max = tl.max(x)
    exp_x = tl.exp(x - x_max)
    softmax_x = exp_x / tl.sum(exp_x)

    # SELU: alpha * exp(x) - alpha for x < 0, else x
    alpha = 1.0507009873554804934193349852946
    selu = tl.where(softmax_x < 0, alpha * tl.exp(softmax_x) - alpha, softmax_x)

    rows = tl.arange(0, BLOCK_IN)
    cols = tl.arange(0, BLOCK_OUT)
    out_ptrs = out_ptr + (row * out_features + col * BLOCK_OUT + cols)[None, :] + rows[:, None] * out_features
    tl.store(out_ptrs, tl.broadcast_to(selu[:, None], (BLOCK_IN, BLOCK_OUT)))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), dtype=x.dtype, device=x.device)
        BLOCK_IN = 128
        BLOCK_OUT = 128
        grid = (x.shape[0], self.out_features // BLOCK_OUT)
        _softmax_selu_kernel[grid](x, out, self.in_features, self.out_features,
                                   BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT)
        return out
