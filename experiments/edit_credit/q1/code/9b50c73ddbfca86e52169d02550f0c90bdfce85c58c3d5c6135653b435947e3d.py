import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_clamp_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    batch, in_features, out_features,
    clamp_min, clamp_max,
    BLOCK_BATCH: tl.constexpr, BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    # x: (batch, in_features)
    # w1: (out_features, in_features), b1: (out_features,)
    # w2: (in_features, out_features), b2: (in_features,)
    # out: (batch, in_features)
    # out = clamp(relu(x @ w1.T + b1) @ w2.T + b2, clamp_min, clamp_max)

    # Each program handles BLOCK_BATCH rows of x
    pid = tl.program_id(0)
    row_start = pid * BLOCK_BATCH

    # Load x block: (BLOCK_BATCH, BLOCK_IN)
    row_off = row_start + tl.arange(0, BLOCK_BATCH)
    row_mask = row_off < batch
    in_off = tl.arange(0, BLOCK_IN)
    x_block = tl.load(x_ptr + row_off[:, None] * in_features + in_off[None, :],
                      mask=row_mask[:, None], other=0.0)

    # Compute hidden = relu(x @ w1.T + b1): (BLOCK_BATCH, out_features)
    # w1 is (out_features, in_features), so w1.T is (in_features, out_features)
    # We need to load w1 and compute the matmul
    # Load w1 block: (BLOCK_IN, BLOCK_OUT) which is w1.T
    out_off = tl.arange(0, BLOCK_OUT)
    w1_block = tl.load(w1_ptr + out_off[None, :] * in_features + in_off[:, None],
                       mask=(out_off < out_features)[None, :], other=0.0)
    # w1_block is (BLOCK_IN, BLOCK_OUT) = w1.T
    hidden = tl.dot(x_block, w1_block)
    # Load b1: (BLOCK_OUT,)
    b1_block = tl.load(b1_ptr + out_off, mask=(out_off < out_features), other=0.0)
    hidden = hidden + b1_block[None, :]
    hidden = tl.maximum(hidden, 0.0)  # ReLU

    # Compute out = hidden @ w2.T + b2: (BLOCK_BATCH, in_features)
    # w2 is (in_features, out_features), so w2.T is (out_features, in_features)
    # We need (BLOCK_BATCH, BLOCK_OUT) @ (BLOCK_OUT, BLOCK_IN)
    # Load w2.T block: (BLOCK_OUT, BLOCK_IN)
    w2_block = tl.load(w2_ptr + in_off[None, :] * out_features + out_off[:, None],
                       mask=(out_off < out_features)[:, None], other=0.0)
    # w2_block is (BLOCK_OUT, BLOCK_IN) = w2.T
    result = tl.dot(hidden, w2_block)
    # Load b2: (BLOCK_IN,)
    b2_block = tl.load(b2_ptr + in_off)
    result = result + b2_block[None, :]
    # Clamp
    result = tl.minimum(tl.maximum(result, clamp_min), clamp_max)

    # Store
    tl.store(out_ptr + row_off[:, None] * in_features + in_off[None, :],
             result, mask=row_mask[:, None])


@triton.jit
def _fused_mlp_clamp_large_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    batch, in_features, out_features,
    clamp_min, clamp_max,
    BLOCK_BATCH: tl.constexpr, BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    # For large tensors: fixed grid of 256 programs, loop tiles with tl.num_programs(0)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Each program handles multiple row tiles
    # Total rows to process: batch
    # Each program handles rows: pid * rows_per_prog + i for i in range
    rows_per_prog = (batch + num_progs - 1) // num_progs

    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, batch)

    for row_off in range(row_start, row_end, BLOCK_BATCH):
        row_idx = row_off + tl.arange(0, BLOCK_BATCH)
        row_mask = row_idx < row_end

        # Load x block
        in_off = tl.arange(0, BLOCK_IN)
        x_block = tl.load(x_ptr + row_idx[:, None] * in_features + in_off[None, :],
                          mask=row_mask[:, None], other=0.0)

        # hidden = relu(x @ w1.T + b1)
        out_off = tl.arange(0, BLOCK_OUT)
        w1_block = tl.load(w1_ptr + out_off[None, :] * in_features + in_off[:, None],
                           mask=(out_off < out_features)[None, :], other=0.0)
        hidden = tl.dot(x_block, w1_block)
        b1_block = tl.load(b1_ptr + out_off, mask=(out_off < out_features), other=0.0)
        hidden = hidden + b1_block[None, :]
        hidden = tl.maximum(hidden, 0.0)

        # result = hidden @ w2.T + b2
        w2_block = tl.load(w2_ptr + in_off[None, :] * out_features + out_off[:, None],
                           mask=(out_off < out_features)[:, None], other=0.0)
        result = tl.dot(hidden, w2_block)
        b2_block = tl.load(b2_ptr + in_off)
        result = result + b2_block[None, :]
        result = tl.minimum(tl.maximum(result, clamp_min), clamp_max)

        tl.store(out_ptr + row_idx[:, None] * in_features + in_off[None, :],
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
        # Get parameters from the module_dict
        linear1 = self.module_dict["linear1"]
        linear2 = self.module_dict["linear2"]
        w1 = linear1.weight  # (out_features, in_features)
        b1 = linear1.bias    # (out_features,)
        w2 = linear2.weight  # (in_features, out_features)
        b2 = linear2.bias    # (in_features,)

        batch = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features

        out = torch.empty((batch, in_features), device=x.device, dtype=x.dtype)

        BLOCK_BATCH = 32
        BLOCK_IN = 128
        BLOCK_OUT = 256

        grid = (triton.cdiv(batch, BLOCK_BATCH),)

        _fused_mlp_clamp_kernel[grid](
            x, w1, b1, w2, b2, out,
            batch, in_features, out_features,
            self.clamp_min, self.clamp_max,
            BLOCK_BATCH=BLOCK_BATCH, BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )

        return out
