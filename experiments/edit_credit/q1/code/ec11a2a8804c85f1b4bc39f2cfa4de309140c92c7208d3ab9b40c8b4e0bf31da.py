import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_diag_hardshrink_kernel(
    x_ptr, w_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_B: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    # Compute y = x @ W^T  (y[b, o] = sum_j x[b, j] * W[o, j]),
    # then out[b] = hardshrink(y[b, b]) for b < min(batch, out_features).
    # Fixed grid of 256 programs; each program loops over batch tiles.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for b0 in range(pid * BLOCK_B, batch_size, num_progs * BLOCK_B):
        offs_b = b0 + tl.arange(0, BLOCK_B)
        b_mask = offs_b < batch_size
        acc = tl.zeros((BLOCK_B,), dtype=x_ptr.dtype.element_ty)
        for i0 in range(0, in_features, BLOCK_I):
            offs_i = i0 + tl.arange(0, BLOCK_I)
            i_mask = offs_i < in_features
            x = tl.load(x_ptr + offs_b[:, None] * in_features + offs_i[None, :],
                        mask=b_mask[:, None] & i_mask[None, :], other=0.0)
            w = tl.load(w_ptr + offs_b[:, None] * in_features + offs_i[None, :],
                        mask=b_mask[:, None] & i_mask[None, :], other=0.0)
            acc += tl.sum(x * w, axis=1)
        result = tl.where((acc > -0.5) & (acc < 0.5), 0.0, acc)
        store_mask = b_mask & (offs_b < out_features)
        tl.store(out_ptr + offs_b, result, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight  # shape [out_features, in_features]
        batch_size = x.shape[0]
        diag_len = batch_size if batch_size < self.out_features else self.out_features
        out = torch.empty(diag_len, dtype=x.dtype, device=x.device)
        BLOCK_B = 32
        BLOCK_I = 64
        grid = (256,)
        _linear_diag_hardshrink_kernel[grid](
            x, weight, out,
            batch_size, self.in_features, self.out_features,
            BLOCK_B=BLOCK_B, BLOCK_I=BLOCK_I,
        )
        return out
