import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu(x_ptr, w_ptr, b_ptr, out_ptr, M, N, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    offs_k = tl.arange(0, BLOCK_SIZE)
    mask_n = offs_n < N
    base = x_ptr + row * K
    w_base = w_ptr + offs_n * K
    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K):
        xv = tl.load(base + k)
        wv = tl.load(w_base + k)
        acc += xv * wv
    acc += tl.load(b_ptr + offs_n)
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + row * N + offs_n, acc, mask=mask_n)


@triton.jit
def _finish(x2_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    mask_n = offs_n < N
    base = x2_ptr + row * N
    vals = tl.load(base + offs_n, mask=mask_n, other=0.0)
    gt = vals > 0.0
    anyrow = tl.max(tl.where(mask_n, gt, False), 0)
    res = anyrow & gt
    tl.store(out_ptr + row * N + offs_n, res, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self._x1 = None
        self._x2 = None

    def forward(self, x):
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias
        K = self.fc1.in_features
        N1 = self.fc1.out_features
        N2 = self.fc2.out_features
        x = x.contiguous()
        M = x.shape[0]
        dev = x.device

        x1 = torch.empty((M, N1), dtype=x.dtype, device=dev)
        BLOCK1 = triton.next_power_of_2(max(N1, 1))
        _linear_relu[(M,)](x, w1, b1, x1, M, N1, K, BLOCK_SIZE=BLOCK1)
        self._x1 = x1

        x2 = torch.empty((M, N2), dtype=x.dtype, device=dev)
        BLOCK2 = triton.next_power_of_2(max(N2, 1))
        _linear_relu[(M,)](x1, w2, b2, x2, M, N2, N1, BLOCK_SIZE=BLOCK2)
        self._x2 = x2

        out = torch.empty((M, N2), dtype=torch.bool, device=dev)
        _finish[(M,)](x2, out, M, N2, BLOCK_SIZE=BLOCK2)
        return out
