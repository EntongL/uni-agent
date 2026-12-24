import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    batch, in_feat, hidden_feat, out_feat,
    BLOCK_B: tl.constexpr, BLOCK_I: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_O: tl.constexpr,
):
    # Each program handles BLOCK_B rows of the batch.
    # Step 1: h = x @ W1^T + b1, shape (BLOCK_B, hidden_feat)
    # Step 2: out = h @ W2^T + b2, shape (BLOCK_B, out_feat)

    pid = tl.program_id(0)
    row_start = pid * BLOCK_B

    # Load x tile: (BLOCK_B, in_feat)
    x_rows = row_start + tl.arange(0, BLOCK_B)
    x_mask = x_rows < batch

    # W1 is (hidden_feat, in_feat), we need x @ W1^T
    # Load x: (BLOCK_B, BLOCK_I)
    x_val = tl.load(x_ptr + x_rows[:, None] * in_feat + tl.arange(0, BLOCK_I)[None, :],
                    mask=x_mask[:, None], other=0.0)

    # Compute h = x @ W1^T + b1
    # W1 is (hidden_feat, in_feat), so W1^T is (in_feat, hidden_feat)
    # h[i, j] = sum_k x[i, k] * W1[j, k]
    h = tl.zeros((BLOCK_B, BLOCK_H), dtype=x_val.dtype)
    for k in range(0, in_feat, BLOCK_I):
        w1_tile = tl.load(w1_ptr + tl.arange(0, BLOCK_H)[:, None] * in_feat + (k + tl.arange(0, BLOCK_I))[None, :])
        h += tl.dot(x_val, tl.trans(w1_tile))

    # Add bias1
    h += tl.load(b1_ptr + tl.arange(0, BLOCK_H))[None, :]

    # Step 2: out = h @ W2^T + b2
    # W2 is (out_feat, hidden_feat), so W2^T is (hidden_feat, out_feat)
    # out[i, j] = sum_k h[i, k] * W2[j, k]
    # Process output in blocks of BLOCK_O
    for o_start in range(0, out_feat, BLOCK_O):
        o_cols = o_start + tl.arange(0, BLOCK_O)
        o_mask = o_cols < out_feat
        # W2 tile: (BLOCK_O, BLOCK_H) from W2[o_cols, :]
        w2_tile = tl.load(w2_ptr + o_cols[:, None] * hidden_feat + tl.arange(0, BLOCK_H)[None, :],
                          mask=o_mask[:, None], other=0.0)
        out_tile = tl.dot(h, tl.trans(w2_tile))
        # Add bias2
        out_tile += tl.load(b2_ptr + o_cols, mask=o_mask, other=0.0)[None, :]
        tl.store(out_ptr + x_rows[:, None] * out_feat + o_cols[None, :],
                 out_tile, mask=x_mask[:, None] & o_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features

    def forward(self, x):
        out = torch.empty(x.shape[0], self.output_features, device=x.device, dtype=x.dtype)
        batch = x.shape[0]
        BLOCK_B = 64
        BLOCK_I = 128
        BLOCK_H = 256
        BLOCK_O = 512
        grid = (triton.cdiv(batch, BLOCK_B),)
        _fused_mlp_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            batch, self.input_features, self.hidden_features, self.output_features,
            BLOCK_B=BLOCK_B, BLOCK_I=BLOCK_I, BLOCK_H=BLOCK_H, BLOCK_O=BLOCK_O,
        )
        return out
