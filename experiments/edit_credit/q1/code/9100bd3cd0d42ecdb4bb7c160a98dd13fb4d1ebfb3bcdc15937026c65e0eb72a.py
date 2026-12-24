import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    N, H, C,
    BLOCK_IN: tl.constexpr,
    BH: tl.constexpr,
    BC: tl.constexpr,
):
    # N = input_size (784), H = hidden_size (500), C = num_classes (10)
    r = tl.program_id(0)
    # fc1: h = relu(x @ W1^T + b1), W1 is (H, N)
    h = tl.zeros((BH,), dtype=tl.float32)
    for i0 in range(0, N, BLOCK_IN):
        offs_i = i0 + tl.arange(0, BLOCK_IN)
        mask_i = offs_i < N
        xv = tl.load(x_ptr + r * N + offs_i, mask=mask_i, other=0.0)
        w1v = tl.load(w1_ptr + tl.arange(0, BH) * N + offs_i,
                      mask=(tl.arange(0, BH) < H)[:, None] & mask_i[None, :],
                      other=0.0)
        h += tl.sum(w1v * xv[None, :], axis=1)
    b1v = tl.load(b1_ptr + tl.arange(0, BH), mask=tl.arange(0, BH) < H, other=0.0)
    h = tl.maximum(h + b1v, 0.0)  # relu
    # softmax over H
    m = tl.max(h, axis=0)
    e = tl.exp(h - m)
    s = tl.sum(e, axis=0)
    p = e / s
    p = tl.minimum(tl.maximum(p, -1.0), 1.0)  # hardtanh
    # fc2: out = p @ W2^T + b2, W2 is (C, H)
    out = tl.zeros((BC,), dtype=tl.float32)
    for h0 in range(0, H, BH):
        offs_h = h0 + tl.arange(0, BH)
        mask_h = offs_h < H
        pv = tl.load(p + offs_h, mask=mask_h, other=0.0)
        w2v = tl.load(w2_ptr + tl.arange(0, BC) * H + offs_h,
                      mask=(tl.arange(0, BC) < C)[:, None] & mask_h[None, :],
                      other=0.0)
        out += tl.sum(w2v * pv[None, :], axis=1)
    b2v = tl.load(b2_ptr + tl.arange(0, BC), mask=tl.arange(0, BC) < C, other=0.0)
    tl.store(out_ptr + r * C + tl.arange(0, BC),
             out + b2v, mask=tl.arange(0, BC) < C)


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
        out = torch.empty((x.shape[0], self.num_classes),
                          device=x.device, dtype=torch.float32)
        grid = (x.shape[0],)
        _fused_kernel[grid](
            x, self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias, out,
            self.input_size, self.hidden_size, self.num_classes,
            BLOCK_IN=128, BH=512, BC=16,
        )
        return out
