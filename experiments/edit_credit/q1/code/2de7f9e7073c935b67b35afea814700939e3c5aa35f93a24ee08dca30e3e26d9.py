import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_diag_hardshrink_kernel(
    x_ptr, w_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= batch_size:
        return
    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
    for i0 in range(0, in_features, BLOCK_IN):
        i = i0 + tl.arange(0, BLOCK_IN)
        i_mask = i < in_features
        x = tl.load(x_ptr + row * in_features + i, mask=i_mask, other=0.0)
        for o0 in range(0, out_features, BLOCK_OUT):
            o = o0 + tl.arange(0, BLOCK_OUT)
            o_mask = o < out_features
            w = tl.load(w_ptr + o * in_features + i,
                        mask=i_mask[:, None] & o_mask[None, :], other=0.0)
            acc += tl.sum(tl.where(o_mask[None, :], w, 0.0), axis=1)
    # only keep diagonal: out[j] = acc[j] where j < min(row+1, out_features)
    j = tl.arange(0, BLOCK_OUT)
    diag_mask = (j == row) & (row < out_features)
    val = tl.where(diag_mask, acc, 0.0)
    val = tl.where((val > 0.5) | (val < -0.5), val, 0.0)
    tl.store(out_ptr + row, val, mask=diag_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.weight = torch.randn(out_features, in_features) * (
            1.0 / (in_features ** 0.5))
        if bias:
            self.bias_param = torch.zeros(out_features)
        else:
            self.bias_param = None

    def forward(self, x):
        x = x.contiguous()
        out = torch.zeros(self.out_features, dtype=x.dtype, device=x.device)
        batch_size = x.shape[0]
        in_features = x.shape[1]
        out_features = self.out_features
        grid = (batch_size,)
        _linear_diag_hardshrink_kernel[grid](
            x, self.weight, out,
            batch_size, in_features, out_features,
            BLOCK_IN=64, BLOCK_OUT=128,
        )
        return out
