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
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    # x: (batch, in_features=128)
    # w1: (out_features=256, in_features=128), b1: (256,)
    # w2: (in_features=128, out_features=256), b2: (128,)
    # out: (batch, in_features=128)
    # out = clamp(relu(x @ w1.T + b1) @ w2.T + b2, clamp_min, clamp_max)
    #
    # w1[out, in] at w1_ptr + out * in_features + in
    # w2[in, out] at w2_ptr + in * out_features + out

    pid = tl.program_id(0)
    row_start = pid * BLOCK_BATCH

    row_off = row_start + tl.arange(0, BLOCK_BATCH)
    row_mask = row_off < batch
    in_off = tl.arange(0, BLOCK_IN)

    # Load x: (BLOCK_BATCH, BLOCK_IN)
    x_block = tl.load(x_ptr + row_off[:, None] * in_features + in_off[None, :],
                      mask=row_mask[:, None], other=0.0)

    result = tl.zeros((BLOCK_BATCH, BLOCK_IN), dtype=x_block.dtype)

    for out_tile in range(0, out_features, BLOCK_OUT):
        out_off = out_tile + tl.arange(0, BLOCK_OUT)

        # w1_tile_T: need (BLOCK_IN, BLOCK_OUT) where [i, o] = w1[o, i]
        # w1[o, i] at w1_ptr + o * in_features + i
        # Load: row=in_off, col=out_off -> w1_ptr + out_off[None,:] * in_features + in_off[:,None]
        # This gives tensor[i_idx, o_idx] = w1[out_off[o_idx], in_off[i_idx]] = w1[o, i]
        w1_tile_T = tl.load(w1_ptr + out_off[None, :] * in_features + in_off[:, None])
        # w1_tile_T is (BLOCK_IN, BLOCK_OUT)
        hidden_tile = tl.dot(x_block, w1_tile_T)  # (BLOCK_BATCH, BLOCK_OUT)
        b1_tile = tl.load(b1_ptr + out_off)
        hidden_tile = hidden_tile + b1_tile[None, :]
        hidden_tile = tl.maximum(hidden_tile, 0.0)

        # w2_tile_T: need (BLOCK_OUT, BLOCK_IN) where [o, i] = w2[i, o]
        # w2[i, o] at w2_ptr + i * out_features + o
        # Load: row=out_off, col=in_off -> w2_ptr + in_off[None,:] * out_features + out_off[:,None]
        # This gives tensor[o_idx, i_idx] = w2[in_off[i_idx], out_off[o_idx]] = w2[i, o]
        w2_tile_T = tl.load(w2_ptr + in_off[None, :] * out_features + out_off[:, None])
        # w2_tile_T is (BLOCK_OUT, BLOCK_IN)
        result += tl.dot(hidden_tile, w2_tile_T)  # (BLOCK_BATCH, BLOCK_IN)

    b2_block = tl.load(b2_ptr + in_off)
    result = result + b2_block[None, :]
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

        BLOCK_BATCH = 16
        BLOCK_IN = 128
        BLOCK_OUT = 64

        grid = (triton.cdiv(batch, BLOCK_BATCH),)

        _fused_mlp_clamp_kernel[grid](
            x, w1, b1, w2, b2, out,
            batch, in_features, out_features,
            self.clamp_min, self.clamp_max,
            BLOCK_BATCH=BLOCK_BATCH, BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
            num_warps=4,
        )

        return out
