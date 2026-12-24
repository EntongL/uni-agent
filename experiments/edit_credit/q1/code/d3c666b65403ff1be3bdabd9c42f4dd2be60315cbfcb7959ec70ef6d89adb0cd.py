import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_diag_hardshrink_kernel(
    x_ptr, w_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_B: tl.constexpr,
    BLOCK_O: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    # Compute full linear: y[b, o] = sum_j x[b, j] * w[o, j]
    # then out[b] = hardshrink(y[b, b]) for b < min(batch, out_features)
    pid = tl.program_id(0)
    offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    b_mask = offs_b < batch_size

    for o0 in range(0, out_features, BLOCK_O):
        offs_o = o0 + tl.arange(0, BLOCK_O)
        o_mask = offs_o < out_features
        # load x tile [BLOCK_B, BLOCK_I]
        acc = tl.zeros((BLOCK_B, BLOCK_O), dtype=x_ptr.dtype.element_ty)
        for i0 in range(0, in_features, BLOCK_I):
            offs_i = i0 + tl.arange(0, BLOCK_I)
            i_mask = offs_i < in_features
            x = tl.load(x_ptr + offs_b[:, None] * in_features + offs_i[None, :],
                        mask=b_mask[:, None] & i_mask[None, :], other=0.0)
            w = tl.load(w_ptr + offs_o[None, :] * in_features + offs_i[:, None],
                        mask=o_mask[None, :] & i_mask[:, None], other=0.0)
            acc += tl.dot(x, tl.trans(w))
        # diagonal: where offs_o == offs_b
        diag = tl.sum(tl.where(offs_o[None, :] == offs_b[:, None], acc, 0.0), axis=1)
        result = tl.where((diag > -0.5) & (diag < 0.5), 0.0, diag)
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
        diag_len = min(batch_size, self.out_features)
        out = torch.empty(diag_len, dtype=x.dtype, device=x.device)
        BLOCK_B = 32
        BLOCK_O = 32
        BLOCK_I = 64
        grid = ((batch_size + BLOCK_B - 1) // BLOCK_B,)
        _linear_diag_hardshrink_kernel[grid](
            x, weight, out,
            batch_size, self.in_features, self.out_features,
            BLOCK_B=BLOCK_B, BLOCK_O=BLOCK_O, BLOCK_I=BLOCK_I,
        )
        return out
