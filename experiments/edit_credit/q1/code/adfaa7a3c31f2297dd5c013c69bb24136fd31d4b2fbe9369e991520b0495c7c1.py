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
    # Bernoulli sample: 1 with probability p, else 0.
    r = tl.rand(offs, 0)
    b = (r < p).to(x.dtype)
    # out shape: (2, N); row 0 = b, row 1 = 1 - b
    tl.store(out_ptr + offs, b, mask=mask)
    tl.store(out_ptr + N + offs, (1 - b), mask=mask)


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
