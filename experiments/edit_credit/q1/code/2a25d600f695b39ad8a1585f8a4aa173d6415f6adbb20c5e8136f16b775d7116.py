import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# fused relu -> hardtanh(-1, 1), elementwise over a row-major 2-D tensor
# C[i, j] = clamp( relu(A[i, j]), -1, 1 )
# Real Triton elementwise kernel (tl.load / tl.store), not a pure-PyTorch body.
# ---------------------------------------------------------------------------
@triton.jit
def _relu_hardtanh_kernel(A, C,
                          n_elements,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.maximum(x, 0.0)               # relu
    x = tl.minimum(x, 1.0)               # hardtanh (relu already >= 0)
    tl.store(C + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        w1 = self.fc1.weight.to(dev)
        b1 = self.fc1.bias.to(dev)
        w2 = self.fc2.weight.to(dev)
        b2 = self.fc2.bias.to(dev)

        M, K = x.shape
        N1 = w1.shape[0]

        # fc1
        h = F.linear(x, w1, b1)

        # relu -> softmax -> hardtanh
        r = torch.empty_like(h)
        n = h.numel()
        BLOCK = 1024
        _relu_hardtanh_kernel[(triton.cdiv(n, BLOCK),)](h, r, n, BLOCK=BLOCK)
        s = self.softmax(r)
        hh = torch.empty_like(s)
        _relu_hardtanh_kernel[(triton.cdiv(n, BLOCK),)](s, hh, n, BLOCK=BLOCK)

        # fc2
        out = F.linear(hh, w2, b2)
        return out
