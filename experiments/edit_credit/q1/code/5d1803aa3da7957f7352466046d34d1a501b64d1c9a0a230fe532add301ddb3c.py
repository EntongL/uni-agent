import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_softmax_hardtanh_kernel(H, OUT, N,
                                  BN: tl.constexpr):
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
        M, K = x.shape
        N = self.hidden_size
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        h = torch.matmul(x, w1.t()) + b1

        p = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BN2 = 1024
        grid = (M,)
        _relu_softmax_hardtanh_kernel[grid](h, p, N, BN=BN2)

        out = torch.matmul(p, w2.t()) + b2
        return out
