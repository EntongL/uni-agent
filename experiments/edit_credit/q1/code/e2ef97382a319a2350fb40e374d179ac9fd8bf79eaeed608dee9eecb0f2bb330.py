import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    in_dim, hid_dim, out_dim,
    BLK_IN: tl.constexpr, BLK_HID: tl.constexpr, BLK_OUT: tl.constexpr,
):
    row = tl.program_id(0)
    # ---- fc1: y1[h] = sum_k w1[h,k]*x[k] + b1[h]; then relu ----
    h_idx = tl.arange(0, BLK_HID)
    h_mask = h_idx < hid_dim
    h = tl.zeros((BLK_HID,), dtype=tl.float32)
    for k0 in range(0, in_dim, BLK_IN):
        k = k0 + tl.arange(0, BLK_IN)
        kmask = k < in_dim
        xv = tl.load(x_ptr + row * in_dim + k, mask=kmask, other=0.0).to(tl.float32)
        w1 = tl.load(w1_ptr + h_idx[:, None] * in_dim + k[None, :],
                     mask=kmask[None, :], other=0.0).to(tl.float32)
        h += tl.sum(w1 * xv[None, :], axis=1)
    b1 = tl.load(b1_ptr + h_idx, mask=h_mask, other=0.0).to(tl.float32)
    h = h + b1
    h = tl.maximum(h, 0.0)  # relu

    # ---- softmax over hidden dim ----
    vmax = tl.max(h, axis=0)
    e = tl.exp(h - vmax)
    s = tl.sum(e, axis=0)
    p = e / s
    p = tl.minimum(tl.maximum(p, -1.0), 1.0)  # hardtanh (no-op on [0,1])

    # ---- fc2: out[o] = sum_h w2[o,h]*p[h] + b2[o] ----
    o_idx = tl.arange(0, BLK_OUT)
    o_mask = o_idx < out_dim
    w2 = tl.load(w2_ptr + o_idx[:, None] * hid_dim + h_idx[None, :],
                 mask=h_mask[None, :], other=0.0).to(tl.float32)
    res = tl.sum(w2 * p[None, :], axis=1)
    b2 = tl.load(b2_ptr + o_idx, mask=o_mask, other=0.0).to(tl.float32)
    res = res + b2
    tl.store(out_ptr + row * out_dim + o_idx, res, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias
        n_rows = x.shape[0]
        out = torch.empty((n_rows, self.num_classes), dtype=torch.float32, device=x.device)
        _fused_kernel[(n_rows,)](
            x, w1, b1, w2, b2, out,
            self.input_size, self.hidden_size, self.num_classes,
            BLK_IN=128, BLK_HID=512, BLK_OUT=16,
        )
        return out
