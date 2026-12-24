import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_clamp_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    batch_size, in_features, out_features,
    clamp_min, clamp_max,
    BLOCK_B: tl.constexpr, BLOCK_I: tl.constexpr, BLOCK_O: tl.constexpr,
):
    # x: (batch_size, in_features)
    # w1: (out_features, in_features), b1: (out_features,)
    # w2: (in_features, out_features), b2: (in_features,)
    # out: (batch_size, in_features)
    # Step 1: h = relu(x @ w1.T + b1)  -> (batch_size, out_features)
    # Step 2: out = clamp(h @ w2.T + b2, clamp_min, clamp_max) -> (batch_size, in_features)

    pid = tl.program_id(0)

    # Load x: (BLOCK_B, BLOCK_I)
    x_offset = pid * BLOCK_B
    x_idx = x_offset + tl.arange(0, BLOCK_B)
    x_mask = x_idx < batch_size
    x_ptrs = x_ptr + x_idx[:, None] * in_features + tl.arange(0, BLOCK_I)[None, :]
    x = tl.load(x_ptrs, mask=x_mask[:, None], other=0.0)

    # h = x @ w1.T + b1, shape (BLOCK_B, BLOCK_O)
    # w1 is (out_features, in_features), so w1.T is (in_features, out_features)
    # We load w1 as (BLOCK_I, BLOCK_O) by transposing
    w1_ptrs = w1_ptr + tl.arange(0, BLOCK_O)[None, :] * in_features + tl.arange(0, BLOCK_I)[:, None]
    w1 = tl.load(w1_ptrs)  # (BLOCK_I, BLOCK_O)
    b1 = tl.load(b1_ptr + tl.arange(0, BLOCK_O))  # (BLOCK_O,)

    h = tl.dot(x, w1) + b1[None, :]  # (BLOCK_B, BLOCK_O)
    h = tl.maximum(h, 0.0)  # ReLU

    # out = h @ w2.T + b2, shape (BLOCK_B, BLOCK_I)
    # w2 is (in_features, out_features), so w2.T is (out_features, in_features)
    w2_ptrs = w2_ptr + tl.arange(0, BLOCK_I)[None, :] * out_features + tl.arange(0, BLOCK_O)[:, None]
    w2 = tl.load(w2_ptrs)  # (BLOCK_O, BLOCK_I)
    b2 = tl.load(b2_ptr + tl.arange(0, BLOCK_I))  # (BLOCK_I,)

    result = tl.dot(h, w2) + b2[None, :]  # (BLOCK_B, BLOCK_I)
    result = tl.minimum(tl.maximum(result, clamp_min), clamp_max)

    out_ptrs = out_ptr + x_idx[:, None] * in_features + tl.arange(0, BLOCK_I)[None, :]
    tl.store(out_ptrs, result, mask=x_mask[:, None])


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
        w1 = linear1.weight  # (out_features, in_features)
        b1 = linear1.bias    # (out_features,)
        w2 = linear2.weight  # (in_features, out_features)
        b2 = linear2.bias    # (in_features,)

        out = torch.empty_like(x)
        batch_size = x.shape[0]

        BLOCK_B = 128
        BLOCK_I = self.in_features
        BLOCK_O = self.out_features

        grid = (1,)
        _fused_mlp_clamp_kernel[grid](
            x, w1, b1, w2, b2, out,
            batch_size, self.in_features, self.out_features,
            self.clamp_min, self.clamp_max,
            BLOCK_B=BLOCK_B, BLOCK_I=BLOCK_I, BLOCK_O=BLOCK_O,
        )
        return out
