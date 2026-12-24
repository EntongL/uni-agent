import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_all_kernel(input1, input2, result, M, N, eps, BLOCK: tl.constexpr):
    acc = 1
    for row in range(0, M):
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        a = tl.load(input1 + row * N + offs, mask=mask, other=0.0)
        b = tl.load(input2 + row * N + offs, mask=mask, other=0.0)
        dot = tl.sum(a * b)
        norm_a = tl.sqrt(tl.sum(a * a) + eps)
        norm_b = tl.sqrt(tl.sum(b * b) + eps)
        sim = dot / (norm_a * norm_b)
        acc = acc * tl.where(sim != 0, 1, 0)
    tl.store(result, acc.to(tl.int8))


class ModelNew(torch.nn.Module):
    def __init__(self, dim, eps):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, input1, input2):
        device = input1.device
        N = input1.shape[-1]
        M = input1.shape[0]
        result = torch.empty(1, device=device, dtype=torch.bool)
        BLOCK = triton.next_power_of_2(N)
        _cosine_all_kernel[(1,)](input1, input2, result, M, N, self.eps, BLOCK=BLOCK)
        return result
