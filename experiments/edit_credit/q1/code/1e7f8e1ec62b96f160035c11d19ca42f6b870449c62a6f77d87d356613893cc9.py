import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_features, out_features,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out_blocks = tl.cdiv(out_features, BLOCK_OUT)
    batch_idx = pid // n_out_blocks
    out_block = pid % n_out_blocks

    out_off = out_block * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_off < out_features

    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for in_start in range(0, in_features, BLOCK_IN):
        in_off = in_start + tl.arange(0, BLOCK_IN)
        in_mask = in_off < in_features
        x = tl.load(x_ptr + batch_idx * in_features + in_off, mask=in_mask, other=0.0)
        w = tl.load(w_ptr + out_off[:, None] * in_features + in_off[None, :],
                    mask=in_mask[None, :], other=0.0)
        acc += tl.sum(x[None, :] * w, axis=1)

    bias = tl.load(b_ptr + out_off, mask=out_mask, other=0.0)
    y = acc + bias
    silu = y * tl.sigmoid(y)
    row_max = tl.max(silu, axis=0)
    tl.store(out_ptr + batch_idx, row_max)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight.contiguous()
        bias = self.linear.bias.contiguous()
        out = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
        batch = x.shape[0]
        BLOCK_OUT = 64
        BLOCK_IN = 128
        grid = (batch * ((self.out_features + BLOCK_OUT - 1) // BLOCK_OUT),)
        _linear_silu_max_kernel[grid](
            x, weight, bias, out,
            batch, self.in_features, self.out_features,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
            num_warps=4,
        )
        return out
