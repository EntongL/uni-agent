import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  n_rows, in_size, hidden_size, num_classes,
                  BLOCK_IN: tl.constexpr, BLOCK_HIDDEN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    row = tl.program_id(0)
    if row >= n_rows:
        return

    # Step 1: fc1 + relu -> compute hidden vector
    # Loop over hidden in chunks of BLOCK_HIDDEN
    # Since hidden_size=500 and BLOCK_HIDDEN=256, we need 2 iterations
    # But we need all hidden values for softmax, so store to temp in out_ptr (reuse)
    # Actually, let's just use a smaller BLOCK_IN to reduce tile size

    h_cols = tl.arange(0, BLOCK_HIDDEN)
    h_mask = h_cols < hidden_size

    # Compute first chunk of hidden
    acc1 = tl.zeros((BLOCK_HIDDEN,), dtype=tl.float32)
    for i in range(0, in_size, BLOCK_IN):
        cols_in = i + tl.arange(0, BLOCK_IN)
        mask_in = cols_in < in_size
        x_tile = tl.load(x_ptr + row * in_size + cols_in, mask=mask_in, other=0.0)
        w_tile = tl.load(w1_ptr + h_cols[:, None] * in_size + cols_in[None, :],
                         mask=h_mask[:, None] & mask_in[None, :], other=0.0)
        acc1 += tl.sum(x_tile[None, :] * w_tile, axis=1)
    bias1 = tl.load(b1_ptr + h_cols, mask=h_mask, other=0.0)
    h1 = acc1 + bias1
    h1 = tl.maximum(h1, 0.0)

    # Compute second chunk of hidden (offset by BLOCK_HIDDEN)
    h_cols2 = BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
    h_mask2 = h_cols2 < hidden_size
    acc2 = tl.zeros((BLOCK_HIDDEN,), dtype=tl.float32)
    for i in range(0, in_size, BLOCK_IN):
        cols_in = i + tl.arange(0, BLOCK_IN)
        mask_in = cols_in < in_size
        x_tile = tl.load(x_ptr + row * in_size + cols_in, mask=mask_in, other=0.0)
        w_tile = tl.load(w1_ptr + h_cols2[:, None] * in_size + cols_in[None, :],
                         mask=h_mask2[:, None] & mask_in[None, :], other=0.0)
        acc2 += tl.sum(x_tile[None, :] * w_tile, axis=1)
    bias2 = tl.load(b1_ptr + h_cols2, mask=h_mask2, other=0.0)
    h2 = acc2 + bias2
    h2 = tl.maximum(h2, 0.0)

    # Step 2: softmax over both chunks
    max_h = tl.maximum(tl.max(tl.where(h_mask, h1, float('-inf')), axis=0),
                       tl.max(tl.where(h_mask2, h2, float('-inf')), axis=0))
    e1 = tl.exp(tl.where(h_mask, h1 - max_h, 0.0))
    e2 = tl.exp(tl.where(h_mask2, h2 - max_h, 0.0))
    sum_e = tl.sum(e1, axis=0) + tl.sum(e2, axis=0)
    e1 = e1 / sum_e
    e2 = e2 / sum_e
    e1 = tl.minimum(tl.maximum(e1, -1.0), 1.0)
    e2 = tl.minimum(tl.maximum(e2, -1.0), 1.0)
    e1 = tl.where(h_mask, e1, 0.0)
    e2 = tl.where(h_mask2, e2, 0.0)

    # Step 3: fc2 -> output
    out_cols = tl.arange(0, BLOCK_OUT)
    out_mask = out_cols < num_classes

    # fc2 from first chunk
    w2_tile1 = tl.load(w2_ptr + out_cols[:, None] * hidden_size + h_cols[None, :],
                       mask=out_mask[:, None] & h_mask[None, :], other=0.0)
    result = tl.sum(e1[None, :] * w2_tile1, axis=1)

    # fc2 from second chunk
    w2_tile2 = tl.load(w2_ptr + out_cols[:, None] * hidden_size + h_cols2[None, :],
                       mask=out_mask[:, None] & h_mask2[None, :], other=0.0)
    result += tl.sum(e2[None, :] * w2_tile2, axis=1)

    b2 = tl.load(b2_ptr + out_cols, mask=out_mask, other=0.0)
    result = result + b2
    tl.store(out_ptr + row * num_classes + out_cols, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        n_rows = x.shape[0]
        dev = x.device
        out = torch.empty((n_rows, self.num_classes), device=dev, dtype=torch.float32)

        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        grid = (n_rows,)
        _fused_kernel[grid](
            x, w1, b1, w2, b2, out,
            n_rows, self.input_size, self.hidden_size, self.num_classes,
            BLOCK_IN=64, BLOCK_HIDDEN=256, BLOCK_OUT=16,
        )

        return out
