import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_clamp_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    batch_size,
    clamp_min, clamp_max,
    IN_FEATURES: tl.constexpr, OUT_FEATURES: tl.constexpr,
    BLOCK_B: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    # x: (batch_size, IN_FEATURES)  IN_FEATURES=128
    # w1: (OUT_FEATURES, IN_FEATURES) OUT_FEATURES=256, stored row-major
    # b1: (OUT_FEATURES,)
    # w2: (IN_FEATURES, OUT_FEATURES), stored row-major
    # b2: (IN_FEATURES,)
    # out: (batch_size, IN_FEATURES)
    #
    # h = relu(x @ w1.T + b1)  -> (batch_size, OUT_FEATURES)
    # out = clamp(h @ w2.T + b2, clamp_min, clamp_max) -> (batch_size, IN_FEATURES)
    #
    # For dot: x (B, IN) @ w1T (IN, OUT_chunk) -> (B, OUT_chunk)
    #   w1T[i, j] = w1[j, i], so load w1 as (IN, OUT_chunk) by indexing:
    #   w1_ptr + i * 1 + j * IN_FEATURES  where i is IN_FEATURES dim, j is OUT_FEATURES dim
    #   Actually w1 is (OUT_FEATURES, IN_FEATURES) row-major: w1[j, i] at w1_ptr + j*IN_FEATURES + i
    #   So w1T[i, j] = w1[j, i] at w1_ptr + j*IN_FEATURES + i
    #   To load w1T as (IN_FEATURES, BLOCK_OUT): index [i, j] = w1_ptr + (n_start+j)*IN_FEATURES + i
    #
    # For dot: h (B, OUT_chunk) @ w2T (OUT_chunk, IN) -> (B, IN)
    #   w2 is (IN_FEATURES, OUT_FEATURES) row-major: w2[i, j] at w2_ptr + i*OUT_FEATURES + j
    #   w2T[j, i] = w2[i, j] at w2_ptr + i*OUT_FEATURES + j
    #   To load w2T as (BLOCK_OUT, IN_FEATURES): index [j, i] = w2_ptr + i*OUT_FEATURES + (n_start+j)

    pid = tl.program_id(0)
    row_start = pid * BLOCK_B
    row_idx = row_start + tl.arange(0, BLOCK_B)
    row_mask = row_idx < batch_size

    # Load full x: (BLOCK_B, IN_FEATURES)
    x_full = tl.load(x_ptr + row_idx[:, None] * IN_FEATURES + tl.arange(0, IN_FEATURES)[None, :],
                     mask=row_mask[:, None], other=0.0)

    # Compute out by tiling over OUT_FEATURES in chunks of BLOCK_OUT
    out_acc = tl.zeros((BLOCK_B, IN_FEATURES), dtype=x_ptr.dtype.element_ty)

    for n_start in range(0, OUT_FEATURES, BLOCK_OUT):
        n_idx = n_start + tl.arange(0, BLOCK_OUT)

        # Load w1T chunk as (IN_FEATURES, BLOCK_OUT): w1T[i, j] = w1[n_start+j, i]
        # w1 is (OUT_FEATURES, IN_FEATURES) row-major: w1[row, col] at w1_ptr + row * IN_FEATURES + col
        # w1T[i, j] = w1[n_start+j, i] at w1_ptr + (n_start+j) * IN_FEATURES + i
        w1T_ptrs = w1_ptr + n_idx[None, :] * IN_FEATURES + tl.arange(0, IN_FEATURES)[:, None]
        w1T = tl.load(w1T_ptrs)  # (IN_FEATURES, BLOCK_OUT)

        b1_chunk = tl.load(b1_ptr + n_idx)  # (BLOCK_OUT,)

        # h_chunk = relu(x @ w1T + b1): (BLOCK_B, IN_FEATURES) @ (IN_FEATURES, BLOCK_OUT) -> (BLOCK_B, BLOCK_OUT)
        h_chunk = tl.maximum(tl.dot(x_full, w1T) + b1_chunk[None, :], 0.0)

        # Load w2T chunk as (BLOCK_OUT, IN_FEATURES): w2T[j, i] = w2[i, n_start+j]
        # w2 is (IN_FEATURES, OUT_FEATURES) row-major: w2[row, col] at w2_ptr + row * OUT_FEATURES + col
        # w2T[j, i] = w2[i, n_start+j] at w2_ptr + i * OUT_FEATURES + (n_start+j)
        w2T_ptrs = w2_ptr + tl.arange(0, IN_FEATURES)[None, :] * OUT_FEATURES + n_idx[:, None]
        w2T = tl.load(w2T_ptrs)  # (BLOCK_OUT, IN_FEATURES)

        # out contribution: h (BLOCK_B, BLOCK_OUT) @ w2T (BLOCK_OUT, IN_FEATURES) -> (BLOCK_B, IN_FEATURES)
        out_acc += tl.dot(h_chunk, w2T)

    # Add bias and clamp
    b2_full = tl.load(b2_ptr + tl.arange(0, IN_FEATURES))
    result = tl.minimum(tl.maximum(out_acc + b2_full[None, :], clamp_min), clamp_max)

    out_ptrs = out_ptr + row_idx[:, None] * IN_FEATURES + tl.arange(0, IN_FEATURES)[None, :]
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
        BLOCK_OUT = 64

        grid = (triton.cdiv(batch_size, BLOCK_B),)
        _fused_mlp_clamp_kernel[grid](
            x, w1, b1, w2, b2, out,
            batch_size,
            self.clamp_min, self.clamp_max,
            IN_FEATURES=self.in_features, OUT_FEATURES=self.out_features,
            BLOCK_B=BLOCK_B, BLOCK_OUT=BLOCK_OUT,
        )
        return out
