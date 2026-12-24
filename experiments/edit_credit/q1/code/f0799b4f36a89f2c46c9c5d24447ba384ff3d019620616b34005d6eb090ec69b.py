import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_features, out_features,
    BLOCK_BATCH: tl.constexpr, BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    # out = relu(x @ w.T + b)
    # x: (batch, in_features), w: (out_features, in_features), b: (out_features)
    # out: (batch, out_features)
    pid = tl.program_id(0)
    row_start = pid * BLOCK_BATCH

    row_off = row_start + tl.arange(0, BLOCK_BATCH)
    row_mask = row_off < batch
    in_off = tl.arange(0, BLOCK_IN)
    out_off = tl.arange(0, BLOCK_OUT)

    x_block = tl.load(x_ptr + row_off[:, None] * in_features + in_off[None, :],
                      mask=row_mask[:, None], other=0.0)
    # w.T[in_off, out_off] = w[out_off, in_off]
    w_block = tl.load(w_ptr + out_off[None, :] * in_features + in_off[:, None])
    result = tl.dot(x_block, w_block)
    b_block = tl.load(b_ptr + out_off)
    result = result + b_block[None, :]
    result = tl.maximum(result, 0.0)

    tl.store(out_ptr + row_off[:, None] * out_features + out_off[None, :],
             result, mask=row_mask[:, None])


@triton.jit
def _linear_clamp_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_features, out_features,
    clamp_min, clamp_max,
    BLOCK_BATCH: tl.constexpr, BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    # out = clamp(x @ w.T + b, clamp_min, clamp_max)
    # x: (batch, in_features), w: (out_features, in_features), b: (out_features)
    # out: (batch, out_features)
    pid = tl.program_id(0)
    row_start = pid * BLOCK_BATCH

    row_off = row_start + tl.arange(0, BLOCK_BATCH)
    row_mask = row_off < batch
    in_off = tl.arange(0, BLOCK_IN)
    out_off = tl.arange(0, BLOCK_OUT)

    x_block = tl.load(x_ptr + row_off[:, None] * in_features + in_off[None, :],
                      mask=row_mask[:, None], other=0.0)
    # w.T[in_off, out_off] = w[out_off, in_off]
    w_block = tl.load(w_ptr + out_off[None, :] * in_features + in_off[:, None])
    result = tl.dot(x_block, w_block)
    b_block = tl.load(b_ptr + out_off)
    result = result + b_block[None, :]
    result = tl.minimum(tl.maximum(result, clamp_min), clamp_max)

    tl.store(out_ptr + row_off[:, None] * out_features + out_off[None, :],
             result, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        linear1 = self.module_dict["linear1"]
        linear2 = self.module_dict["linear2"]
        w1 = linear1.weight
        b1 = linear1.bias
        w2 = linear2.weight
        b2 = linear2.bias

        batch = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features

        # Step 1: hidden = relu(x @ w1.T + b1), shape (batch, out_features)
        hidden = torch.empty((batch, out_features), device=x.device, dtype=x.dtype)
        BLOCK_BATCH = 32
        BLOCK_IN = 128
        BLOCK_OUT = 256
        grid1 = (triton.cdiv(batch, BLOCK_BATCH),)
        _linear_relu_kernel[grid1](
            x, w1, b1, hidden,
            batch, in_features, out_features,
            BLOCK_BATCH=BLOCK_BATCH, BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
            num_warps=4,
        )

        # Step 2: out = clamp(hidden @ w2.T + b2, clamp_min, clamp_max), shape (batch, in_features)
        out = torch.empty((batch, in_features), device=x.device, dtype=x.dtype)
        BLOCK_BATCH2 = 32
        BLOCK_IN2 = 256
        BLOCK_OUT2 = 128
        grid2 = (triton.cdiv(batch, BLOCK_BATCH2),)
        _linear_clamp_kernel[grid2](
            hidden, w2, b2, out,
            batch, out_features, in_features,
            self.clamp_min, self.clamp_max,
            BLOCK_BATCH=BLOCK_BATCH2, BLOCK_IN=BLOCK_IN2, BLOCK_OUT=BLOCK_OUT2,
            num_warps=4,
        )

        return out
