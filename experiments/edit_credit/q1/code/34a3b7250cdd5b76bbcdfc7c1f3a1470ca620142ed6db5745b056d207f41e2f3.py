import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_clamp_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    batch, in_features, out_features,
    clamp_min, clamp_max,
    BLOCK_BATCH: tl.constexpr,
    BLOCK_K1: tl.constexpr,
    BLOCK_K2: tl.constexpr,
):
    # x: (batch, in_features=128)
    # w1: (out_features=256, in_features=128)  -- nn.Linear weight shape
    # b1: (256,)
    # w2: (in_features=128, out_features=256)  -- nn.Linear weight shape
    # b2: (128,)
    # out: (batch, in_features=128)
    #
    # hidden = relu(x @ w1.T + b1)   -> (batch, 256)
    # out = clamp(hidden @ w2.T + b2, min, max)  -> (batch, 128)
    #
    # w1.T: (128, 256), w1.T[i, o] = w1[o, i] at w1_ptr + o * in_features + i
    # w2.T: (256, 128), w2.T[o, i] = w2[i, o] at w2_ptr + i * out_features + o

    pid = tl.program_id(0)
    row_start = pid * BLOCK_BATCH
    row_off = row_start + tl.arange(0, BLOCK_BATCH)
    row_mask = row_off < batch

    # --- First linear: hidden = relu(x @ w1.T + b1) ---
    # x: (BLOCK_BATCH, in_features=128)
    # w1.T: (in_features=128, out_features=256)
    # We need to compute (BLOCK_BATCH, 128) @ (128, 256) = (BLOCK_BATCH, 256)
    # Load x: (BLOCK_BATCH, 128)
    x_block = tl.load(x_ptr + row_off[:, None] * in_features + tl.arange(0, BLOCK_K1)[None, :],
                      mask=row_mask[:, None], other=0.0)
    # Load w1.T: (128, 256) where [i, o] = w1[o, i] at w1_ptr + o * 128 + i
    # w1 is (256, 128), so w1[o, i] is at w1_ptr + o * in_features + i
    # w1.T[i, o] = w1[o, i]
    # We load w1 as (256, 128) then transpose: w1[o, i] at w1_ptr + o * in_features + i
    # For tl.dot we need (128, 256): element [i, o] = w1[o, i]
    # Load w1 directly as (out_features, in_features) = (256, 128):
    w1_block = tl.load(w1_ptr + tl.arange(0, out_features)[:, None] * in_features + tl.arange(0, in_features)[None, :])
    # w1_block is (256, 128), w1_block[o, i] = w1[o, i]
    # We need w1.T which is (128, 256): w1.T[i, o] = w1[o, i]
    # tl.dot(x_block (BLOCK_BATCH, 128), w1_block.T (128, 256))
    # In Triton, we can use tl.trans:
    w1_T = tl.trans(w1_block)  # (128, 256)
    hidden = tl.dot(x_block, w1_T)  # (BLOCK_BATCH, 256)
    # Add bias
    b1_block = tl.load(b1_ptr + tl.arange(0, out_features))
    hidden = hidden + b1_block[None, :]
    # ReLU
    hidden = tl.maximum(hidden, 0.0)

    # --- Second linear: out = clamp(hidden @ w2.T + b2, min, max) ---
    # hidden: (BLOCK_BATCH, 256)
    # w2: (128, 256), w2[i, o] at w2_ptr + i * out_features + o
    # w2.T: (256, 128), w2.T[o, i] = w2[i, o]
    # Load w2 as (128, 256):
    w2_block = tl.load(w2_ptr + tl.arange(0, in_features)[:, None] * out_features + tl.arange(0, out_features)[None, :])
    # w2_block is (128, 256), w2_block[i, o] = w2[i, o]
    # w2.T is (256, 128): w2.T[o, i] = w2[i, o]
    w2_T = tl.trans(w2_block)  # (256, 128)
    result = tl.dot(hidden, w2_T)  # (BLOCK_BATCH, 128)
    # Add bias
    b2_block = tl.load(b2_ptr + tl.arange(0, in_features))
    result = result + b2_block[None, :]
    # Clamp
    result = tl.minimum(tl.maximum(result, clamp_min), clamp_max)

    tl.store(out_ptr + row_off[:, None] * in_features + tl.arange(0, in_features)[None, :],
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

        out = torch.empty((batch, in_features), device=x.device, dtype=x.dtype)
        BLOCK_BATCH = 32
        grid = (triton.cdiv(batch, BLOCK_BATCH),)
        _fused_mlp_clamp_kernel[grid](
            x, w1, b1, w2, b2, out,
            batch, in_features, out_features,
            self.clamp_min, self.clamp_max,
            BLOCK_BATCH=BLOCK_BATCH, BLOCK_K1=in_features, BLOCK_K2=out_features,
            num_warps=4,
        )
        return out
