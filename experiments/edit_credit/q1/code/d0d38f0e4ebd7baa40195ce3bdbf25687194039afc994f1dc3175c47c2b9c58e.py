import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_all_kernel(input1, input2, out, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(input1 + row * N + offs, mask=mask, other=0.0)
    b = tl.load(input2 + row * N + offs, mask=mask, other=0.0)
    dot = tl.sum(a * b)
    norm_a = tl.sqrt(tl.sum(a * a) + eps)
    norm_b = tl.sqrt(tl.sum(b * b) + eps)
    sim = dot / (norm_a * norm_b)
    tl.store(out + row, sim)


@triton.jit
def _all_kernel(out, result, N, BLOCK: tl.constexpr):
    acc = tl.full([1], 1, dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(out + offs, mask=mask, other=1.0)
        acc = acc * tl.min(tl.where(vals != 0, 1, 0))
    tl.store(result, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, eps):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, input1, input2):
        device = input1.device
        N = input1.shape[-1]
        rows = input1.shape[0]
        sim = torch.empty(rows, device=device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(N)
        _cosine_all_kernel[(rows,)](input1, input2, sim, N, self.eps, BLOCK=BLOCK)
        result = torch.empty(1, device=device, dtype=torch.int32)
        _all_kernel[(1,)](sim, result, rows, BLOCK=256)
        return result.to(torch.bool)
