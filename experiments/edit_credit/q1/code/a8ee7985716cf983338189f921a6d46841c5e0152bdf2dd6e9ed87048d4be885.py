import torch
import triton
import triton.language as tl


@triton.jit
def _bernoulli_stack_kernel(x_ptr, out_ptr, probability, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    p = x * probability
    # Deterministic per-element hash in [0,1) for the Bernoulli draw.
    h = (offs.to(tl.uint64) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9
    h = (h ^ (h >> 27)) * 0x94D049BB133111EB
    h = h ^ (h >> 31)
    u = (h & 0xFFFFFFFF).to(tl.float32) * (1.0 / 4294967296.0)
    b = (u < p).to(tl.float32)
    # out shape [2, N]; row0 = b, row1 = 1 - b
    tl.store(out_ptr + offs, b, mask=mask)
    tl.store(out_ptr + N + offs, 1.0 - b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, probability):
        super().__init__()
        self.probability = probability

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((2, N), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _bernoulli_stack_kernel[grid](x, out, self.probability, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
