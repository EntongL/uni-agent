import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  in_size, hidden, n_classes,
                  BLOCK_IN: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_NC: tl.constexpr):
    # One program per input row.
    # Computes: h = relu(x @ w1.T + b1); h = softmax(h, axis=1);
    #           h = hardtanh(h); out = h @ w2.T + b2
    row = tl.program_id(0)

    # --- fc1 + relu: h[hidden] = relu(sum_k x[k] * w1[n, k] + b1[n]) ---
    h = tl.zeros((BLOCK_H,), dtype=tl.float32)
    h_off = tl.arange(0, BLOCK_H)
    h_mask = h_off < hidden
    for k0 in range(0, in_size, BLOCK_IN):
        k_off = k0 + tl.arange(0, BLOCK_IN)
        k_mask = k_off < in_size
        x_vec = tl.load(x_ptr + row * in_size + k_off, mask=k_mask, other=0.0)
        w_tile = tl.load(w1_ptr + h_off[:, None] * in_size + k_off[None, :],
                         mask=h_mask[:, None] & k_mask[None, :], other=0.0)
        h += tl.sum(w_tile * x_vec[None, :], axis=1)
    b1 = tl.load(b1_ptr + h_off, mask=h_mask, other=0.0)
    h += b1
    h = tl.maximum(h, 0.0)  # relu

    # --- softmax over the full hidden row ---
    h_max = tl.max(h, axis=0)
    exp_h = tl.exp(h - h_max)
    exp_h = tl.where(h_mask, exp_h, 0.0)
    denom = tl.sum(exp_h, axis=0)
    h = exp_h / denom

    # --- hardtanh ---
    h = tl.minimum(tl.maximum(h, -1.0), 1.0)

    # --- fc2: out[n] = sum_m h[m] * w2[n, m] + b2[n] ---
    nc_off = tl.arange(0, BLOCK_NC)
    nc_mask = nc_off < n_classes
    w2_tile = tl.load(w2_ptr + nc_off[:, None] * hidden + h_off[None, :],
                      mask=nc_mask[:, None] & h_mask[None, :], other=0.0)
    out = tl.sum(w2_tile * h[None, :], axis=1)
    b2 = tl.load(b2_ptr + nc_off, mask=nc_mask, other=0.0)
    out += b2
    tl.store(out_ptr + row * n_classes + nc_off, out, mask=nc_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        dev = x.device
        out = torch.empty(rows, self.num_classes, device=dev, dtype=torch.float32)
        grid = (rows,)
        _fused_kernel[grid](x, self.fc1.weight, self.fc1.bias,
                            self.fc2.weight, self.fc2.bias, out,
                            self.input_size, self.hidden_size, self.num_classes,
                            BLOCK_IN=128, BLOCK_H=512, BLOCK_NC=16)
        return out
