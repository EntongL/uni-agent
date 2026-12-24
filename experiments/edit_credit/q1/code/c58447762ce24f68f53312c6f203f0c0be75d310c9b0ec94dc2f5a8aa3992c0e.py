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
    #
    # w1.T: (in_features, out_features) -> x @ w1.T gives (batch, out_features)
    # w2.T: (out_features, in_features) -> hidden @ w2.T gives (batch, in_features)

    pid = tl.program_id(0)
    row_start = pid * BLOCK_BATCH

    row_off = row_start + tl.arange(0, BLOCK_BATCH)
    row_mask = row_off < batch
    in_off = tl.arange(0, BLOCK_IN)
    x_block = tl.load(x_ptr + row_off[:, None] * in_features + in_off[None, :],
                      mask=row_mask[:, None], other=0.0)

    # Accumulate result over out_features tiles
    result = tl.zeros((BLOCK_BATCH, BLOCK_IN), dtype=x_block.dtype)

    for out_tile in range(0, out_features, BLOCK_OUT):
        out_off = out_tile + tl.arange(0, BLOCK_OUT)

        # Load w1 tile for computing hidden:
        # w1 is (out_features, in_features), w1[out_off, in_off] at w1_ptr + out_off * in_features + in_off
        # We need x @ w1.T, so we need w1.T[in_off, out_off] = w1[out_off, in_off]
        # Load as (BLOCK_IN, BLOCK_OUT): w1.T[in_off, out_off]
        w1_tile = tl.load(w1_ptr + out_off[None, :] * in_features + in_off[:, None])
        # w1_tile is (BLOCK_IN, BLOCK_OUT) = w1.T tile
        # hidden_tile = x_block @ w1_tile: (BLOCK_BATCH, BLOCK_OUT)
        hidden_tile = tl.dot(x_block, w1_tile)
        # Load b1 tile
        b1_tile = tl.load(b1_ptr + out_off)
        hidden_tile = hidden_tile + b1_tile[None, :]
        # ReLU
        hidden_tile = tl.maximum(hidden_tile, 0.0)

        # Load w2 tile for computing result:
        # w2 is (in_features, out_features), w2[in_off, out_off] at w2_ptr + in_off * out_features + out_off
        # We need hidden @ w2.T, so we need w2.T[out_off, in_off] = w2[in_off, out_off]
        # Load as (BLOCK_OUT, BLOCK_IN): w2.T[out_off, in_off]
        w2_tile = tl.load(w2_ptr + in_off[None, :] * out_features + out_off[:, None])
        # w2_tile is (BLOCK_OUT, BLOCK_IN) = w2.T tile
        # result += hidden_tile @ w2_tile: (BLOCK_BATCH, BLOCK_OUT) @ (BLOCK_OUT, BLOCK_IN)
        result += tl.dot(hidden_tile, w2_tile)

    # Add b2
    b2_block = tl.load(b2_ptr + in_off)
    result = result + b2_block[None, :]
    # Clamp
    result = tl.minimum(tl.maximum(result, clamp_min), clamp_max)

    tl.store(out_ptr + row_off[:, None] * in_features + in_off[None, :],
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
        BLOCK_IN = 128
        BLOCK_OUT = 128

        grid = (triton.cdiv(batch, BLOCK_BATCH),)

        _fused_mlp_clamp_kernel[grid](
            x, w1, b1, w2, b2, out,
            batch, in_features, out_features,
            self.clamp_min, self.clamp_max,
            BLOCK_BATCH=BLOCK_BATCH, BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
            num_warps=4,
        )

        return out
