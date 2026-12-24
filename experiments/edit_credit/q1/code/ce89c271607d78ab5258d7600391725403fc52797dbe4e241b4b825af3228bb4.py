import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_clamp_fused_kernel(
    x1_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    batch, in_features, out_features,
    clamp_min, clamp_max,
    BLOCK: tl.constexpr,
):
    # This kernel computes: out = clamp(relu(x1 @ w1.T + b1) @ w2.T + b2, min, max)
    # But we split it: first compute hidden = x1 @ w1.T + b1 using torch,
    # then this kernel does relu + second matmul + clamp.
    # Actually, let's just do element-wise relu on hidden, then the second linear + clamp.
    #
    # For now, let's just do the element-wise part:
    # Input: x1 (batch, out_features) = result of first linear (before relu)
    # We compute: hidden = relu(x1), then out = clamp(hidden @ w2.T + b2, min, max)
    #
    # But we can't do matmul element-wise easily. Let's use a different strategy.
    #
    # Actually, let me just do a simple element-wise kernel that:
    # 1. Reads x1 (pre-relu hidden)
    # 2. Applies relu
    # 3. Stores to a temp buffer
    # Then a second kernel does the second linear + clamp.
    #
    # For this kernel: just do relu
    pid = tl.program_id(0)
    offset = pid * BLOCK
    idx = offset + tl.arange(0, BLOCK)
    n = batch * out_features
    mask = idx < n
    vals = tl.load(x1_ptr + idx, mask=mask, other=0.0)
    result = tl.maximum(vals, 0.0)
    tl.store(x1_ptr + idx, result, mask=mask)  # in-place relu


@triton.jit
def _second_linear_clamp_kernel(
    hidden_ptr, w2_ptr, b2_ptr, out_ptr,
    batch, in_features, out_features,
    clamp_min, clamp_max,
    BLOCK_BATCH: tl.constexpr,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    # hidden: (batch, out_features=256) - already relu'd
    # w2: (in_features=128, out_features=256)
    # b2: (128,)
    # out: (batch, in_features=128)
    # out = clamp(hidden @ w2.T + b2, clamp_min, clamp_max)
    # w2.T: (256, 128), w2.T[o, i] = w2[i, o] at w2_ptr + i * 256 + o

    pid = tl.program_id(0)
    row_start = pid * BLOCK_BATCH
    row_off = row_start + tl.arange(0, BLOCK_BATCH)
    row_mask = row_off < batch

    in_idx = tl.arange(0, BLOCK_IN)  # 0..127
    out_idx = tl.arange(0, BLOCK_OUT)  # 0..255

    # Load hidden: (BLOCK_BATCH, 256)
    hidden_block = tl.load(hidden_ptr + row_off[:, None] * out_features + out_idx[None, :],
                           mask=row_mask[:, None], other=0.0)
    # Load w2.T: (256, 128) where [o, i] = w2[i, o] at w2_ptr + i * 256 + o
    w2_T = tl.load(w2_ptr + in_idx[None, :] * out_features + out_idx[:, None])
    # w2_T is (256, 128)
    result = tl.dot(hidden_block, w2_T)  # (BLOCK_BATCH, 128)
    b2_block = tl.load(b2_ptr + in_idx)
    result = result + b2_block[None, :]
    result = tl.minimum(tl.maximum(result, clamp_min), clamp_max)

    tl.store(out_ptr + row_off[:, None] * in_features + in_idx[None, :],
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

        # First linear: hidden = x @ w1.T + b1 (use torch for GEMM)
        hidden = torch.addmm(b1, x, w1.T)

        # Apply relu in-place using Triton
        n_elements = batch * out_features
        BLOCK = 4096
        grid_relu = (triton.cdiv(n_elements, BLOCK),)
        _relu_clamp_fused_kernel[grid_relu](
            hidden, w1, b1, w2, b2, hidden,
            batch, in_features, out_features,
            self.clamp_min, self.clamp_max,
            BLOCK=BLOCK,
            num_warps=4,
        )

        # Second linear + clamp using Triton
        out = torch.empty((batch, in_features), device=x.device, dtype=x.dtype)
        BLOCK_BATCH = 16
        grid2 = (triton.cdiv(batch, BLOCK_BATCH),)
        _second_linear_clamp_kernel[grid2](
            hidden, w2, b2, out,
            batch, in_features, out_features,
            self.clamp_min, self.clamp_max,
            BLOCK_BATCH=BLOCK_BATCH, BLOCK_IN=128, BLOCK_OUT=256,
            num_warps=4,
        )

        return out
