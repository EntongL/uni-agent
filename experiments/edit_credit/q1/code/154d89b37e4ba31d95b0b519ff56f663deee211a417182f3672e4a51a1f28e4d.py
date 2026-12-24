import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_softmax_hardtanh(
    x_ptr, out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    # Row-wise: y = hardtanh(softmax(max(x, 0)))
    # Computed in fp16 to track the reference's fp16 elementwise ops.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float16)
    x = tl.maximum(x, 0.0)
    row_max = tl.max(x, axis=0)
    exp = tl.exp(x - row_max)
    denom = tl.sum(exp, axis=0)
    p = exp / denom
    p = tl.minimum(tl.maximum(p, -1.0), 1.0)

    tl.store(out_ptr + row * N + offs, p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size
        C = self.num_classes
        x = x.contiguous()

        # fc1: x @ W1^T + b1  (batched as 1; platform tensor-core GEMM)
        w1t = self.fc1.weight.t()
        b1 = self.fc1.bias.view(1, 1, N).expand(1, M, N).contiguous()
        h1 = torch.baddbmm(b1, x.unsqueeze(0), w1t.unsqueeze(0)).view(M, N)

        # ReLU -> Softmax(dim=1) -> Hardtanh via Triton kernel (fp16)
        h2 = torch.empty_like(h1)
        _relu_softmax_hardtanh[(M,)](
            h1, h2, N, BLOCK_N=triton.next_power_of_2(N), num_warps=8,
        )

        # fc2: h2 @ W2^T + b2
        w2t = self.fc2.weight.t()
        b2 = self.fc2.bias.view(1, 1, C).expand(1, M, C).contiguous()
        out = torch.baddbmm(b2, h2.unsqueeze(0), w2t.unsqueeze(0)).view(M, C)
        return out
