import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_softmax_hardtanh_kernel(H, OUT, N,
                                  BN: tl.constexpr):
    # One program per row. Softmax is a full-row elementwise op, so each
    # output value depends only on its own row -> deterministic.
    row = tl.program_id(0)
    offs = tl.arange(0, BN)
    mask = offs < N
    x = tl.load(H + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.maximum(x, 0.0)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    p = tl.minimum(p, 1.0)
    p = tl.maximum(p, -1.0)
    tl.store(OUT + row * N + offs, p, mask=mask)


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
        M = x.shape[0]
        N = self.hidden_size

        # Same NPU Linear ops as the reference (deterministic fp32).
        h = self.fc1(x)

        p = torch.empty_like(h)
        BN2 = 1024
        grid = (M,)
        _relu_softmax_hardtanh_kernel[grid](h, p, N, BN=BN2)

        out = self.fc2(p)
        return out
