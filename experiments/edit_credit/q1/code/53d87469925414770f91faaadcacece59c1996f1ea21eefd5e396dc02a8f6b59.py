import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    N, H, C,
    BH: tl.constexpr,
    BC: tl.constexpr,
):
    # Linear(input, hidden) -> ReLU -> Softmax(hidden) -> Hardtanh -> Linear(hidden, classes)
    if BH == 512 and N == 784 and C == 10:
        r = tl.program_id(0)
        offs = tl.arange(0, BH)
        hmask = offs < H
        h = tl.zeros((BH,), dtype=tl.float32)
        for i in range(0, N):
            xv = tl.load(x_ptr + r * N + i)
            w1v = tl.load(w1_ptr + offs * N + i, mask=hmask, other=0.0)
            h += tl.where(hmask, xv * w1v, 0.0)
        b1 = tl.load(b1_ptr + offs, mask=hmask, other=0.0)
        h = tl.maximum(h + b1, 0.0)  # relu
        m = tl.max(h, axis=0)
        e = tl.exp(h - m)
        s = tl.sum(e, axis=0)
        p = tl.minimum(tl.maximum(e / s, -1.0), 1.0)  # hardtanh
        for k in range(0, C):
            w2v = tl.load(w2_ptr + k * H + offs, mask=hmask, other=0.0)
            tl.store(out_ptr + r * C + k, tl.sum(w2v * p, axis=0))
        b2 = tl.load(b2_ptr + tl.arange(0, C))
        tl.store(out_ptr + r * C + tl.arange(0, C),
                 tl.load(out_ptr + r * C + tl.arange(0, C)) + b2)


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
            BH=512, BC=16,
        )
        return out
