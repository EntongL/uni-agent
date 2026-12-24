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
    h_cols = tl.arange(0, BLOCK_HIDDEN)
    h_mask = h_cols < hidden_size
    acc1 = tl.zeros((BLOCK_HIDDEN,), dtype=tl.float32)
    for i in range(0, in_size, BLOCK_IN):
        cols_in = i + tl.arange(0, BLOCK_IN)
        mask_in = cols_in < in_size
        x_tile = tl.load(x_ptr + row * in_size + cols_in, mask=mask_in, other=0.0)
        w_tile = tl.load(w1_ptr + h_cols[:, None] * in_size + cols_in[None, :],
                         mask=h_mask[:, None] & mask_in[None, :], other=0.0)
        acc1 += tl.sum(x_tile[None, :] * w_tile, axis=1)
    bias1 = tl.load(b1_ptr + h_cols, mask=h_mask, other=0.0)
    h = acc1 + bias1
    h = tl.maximum(h, 0.0)

    # Step 2: softmax + hardtanh along the hidden dimension
    h_safe = tl.where(h_mask, h, float('-inf'))
    h_shifted = h_safe - tl.max(h_safe, axis=0)
    e = tl.exp(h_shifted)
    e = e / tl.sum(e, axis=0)
    e = tl.minimum(tl.maximum(e, -1.0), 1.0)
    e = tl.where(h_mask, e, 0.0)

    # Step 3: fc2 -> output
    out_cols = tl.arange(0, BLOCK_OUT)
    out_mask = out_cols < num_classes
    w2_tile = tl.load(w2_ptr + out_cols[:, None] * hidden_size + h_cols[None, :],
                      mask=out_mask[:, None] & h_mask[None, :], other=0.0)
    result = tl.sum(e[None, :] * w2_tile, axis=1)
    bias2 = tl.load(b2_ptr + out_cols, mask=out_mask, other=0.0)
    result = result + bias2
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
            BLOCK_IN=128, BLOCK_HIDDEN=512, BLOCK_OUT=16,
        )

        return out
