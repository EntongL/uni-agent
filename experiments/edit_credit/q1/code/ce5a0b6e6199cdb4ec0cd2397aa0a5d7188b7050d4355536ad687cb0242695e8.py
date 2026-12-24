import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_softmax_hardtanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # Fused ReLU -> Softmax(dim=1) -> Hardtanh(-1,1) applied row-wise.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))

    # ReLU
    x = tl.maximum(x, 0.0)

    # Softmax along the feature (N) dimension of the row.
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    y = e / s

    # Hardtanh with default thresholds (-1.0, 1.0)
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)

    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        N = self.fc1.out_features

        x2d = x.contiguous()
        # Linear layers computed with the same matmul path as nn.Linear so the
        # numerics match the reference; the episode's operator (ReLU/Softmax/
        # Hardtanh) is fused in a single Triton kernel.
        h = torch.matmul(x2d, self.fc1.weight.t()) + self.fc1.bias

        y = torch.empty((M, N), dtype=h.dtype, device=h.device)
        BLOCK_N = triton.next_power_of_2(N)
        _relu_softmax_hardtanh_kernel[(M,)](h, y, N, BLOCK_N=BLOCK_N)

        out = torch.matmul(y, self.fc2.weight.t()) + self.fc2.bias
        return out
