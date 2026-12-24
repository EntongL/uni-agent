import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_diag_hardshrink_kernel(
    x_ptr, w_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_B: tl.constexpr, BLOCK_I: tl.constexpr, BLOCK_O: tl.constexpr,
):
    # x: [batch_size, in_features]
    # w: [out_features, in_features]
    # y = x @ w.T  -> [batch_size, out_features]
    # diag: take y[i, i] for i in range(min(batch_size, out_features))
    # hardshrink: v if abs(v) > 0.5 else 0
    b_idx = tl.program_id(0)
    if b_idx >= batch_size:
        return
    # accumulate y[b_idx, :] over in_features in tiles
    o_offsets = tl.arange(0, BLOCK_O)
    acc = tl.zeros((BLOCK_O,), dtype=x_ptr.dtype.element_ty)
    for i_start in range(0, in_features, BLOCK_I):
        i_offsets = i_start + tl.arange(0, BLOCK_I)
        x_vals = tl.load(x_ptr + b_idx * in_features + i_offsets,
                         mask=i_offsets < in_features, other=0.0)
        w_vals = tl.load(w_ptr + o_offsets[None, :] * in_features + i_offsets[:, None],
                         mask=(i_offsets[:, None] < in_features) & (o_offsets[None, :] < out_features),
                         other=0.0)
        acc += tl.sum(w_vals * x_vals[:, None], axis=0)
    # hardshrink
    acc = tl.where(tl.abs(acc) > 0.5, acc, 0.0)
    tl.store(out_ptr + b_idx, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        batch_size = x.shape[0]
        out = torch.empty(batch_size, device=x.device, dtype=x.dtype)
        BLOCK_O = triton.next_power_of_2(self.out_features)
        BLOCK_I = 64
        grid = (batch_size,)
        _linear_diag_hardshrink_kernel[grid](
            x, w, out,
            batch_size, self.in_features, self.out_features,
            BLOCK_B=1, BLOCK_I=BLOCK_I, BLOCK_O=BLOCK_O,
        )
        return out
