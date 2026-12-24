import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_clamp_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    batch_size, in_features, out_features,
    clamp_min, clamp_max,
    BLOCK_B: tl.constexpr, BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    # x: (batch_size, in_features)  in_features=128
    # w1: (out_features, in_features) out_features=256
    # b1: (out_features,)
    # w2: (in_features, out_features)
    # b2: (in_features,)
    # out: (batch_size, in_features)
    #
    # h = relu(x @ w1.T + b1)  -> (batch_size, out_features)
    # out = clamp(h @ w2.T + b2, clamp_min, clamp_max) -> (batch_size, in_features)
    #
    # BLOCK_IN=128 (full in_features), BLOCK_OUT=64 (tile over out_features)
    # Each program handles BLOCK_B rows.

    pid = tl.program_id(0)
    row_start = pid * BLOCK_B
    row_idx = row_start + tl.arange(0, BLOCK_B)
    row_mask = row_idx < batch_size

    # Load full x: (BLOCK_B, BLOCK_IN) where BLOCK_IN=128=in_features
    x_full = tl.load(x_ptr + row_idx[:, None] * in_features + tl.arange(0, BLOCK_IN)[None, :],
                     mask=row_mask[:, None], other=0.0)

    # Compute out by tiling over out_features in chunks of BLOCK_OUT
    out_acc = tl.zeros((BLOCK_B, BLOCK_IN), dtype=x_ptr.dtype.element_ty)

    for n_start in range(0, out_features, BLOCK_OUT):
        n_idx = n_start + tl.arange(0, BLOCK_OUT)
        # w1_chunk: (BLOCK_OUT, BLOCK_IN)
        w1_chunk = tl.load(w1_ptr + n_idx[:, None] * in_features + tl.arange(0, BLOCK_IN)[None, :])
        b1_chunk = tl.load(b1_ptr + n_idx)
        # h_chunk: (BLOCK_B, BLOCK_OUT)
        h_chunk = tl.maximum(tl.dot(x_full, tl.trans(w1_chunk)) + b1_chunk[None, :], 0.0)
        # w2_chunk: (BLOCK_IN, BLOCK_OUT)
        w2_chunk = tl.load(w2_ptr + tl.arange(0, BLOCK_IN)[:, None] * out_features + n_idx[None, :])
        # out contribution: (BLOCK_B, BLOCK_OUT) @ (BLOCK_OUT, BLOCK_IN) = (BLOCK_B, BLOCK_IN)
        out_acc += tl.dot(h_chunk, tl.trans(w2_chunk))

    # Add bias and clamp
    b2_full = tl.load(b2_ptr + tl.arange(0, BLOCK_IN))
    result = tl.minimum(tl.maximum(out_acc + b2_full[None, :], clamp_min), clamp_max)

    out_ptrs = out_ptr + row_idx[:, None] * in_features + tl.arange(0, BLOCK_IN)[None, :]
    tl.store(out_ptrs, result, mask=row_mask[:, None])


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

        out = torch.empty_like(x)
        batch_size = x.shape[0]

        BLOCK_B = 16
        BLOCK_IN = self.in_features   # 128
        BLOCK_OUT = 64

        grid = (triton.cdiv(batch_size, BLOCK_B),)
        _fused_mlp_clamp_kernel[grid](
            x, w1, b1, w2, b2, out,
            batch_size, self.in_features, self.out_features,
            self.clamp_min, self.clamp_max,
            BLOCK_B=BLOCK_B, BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out
