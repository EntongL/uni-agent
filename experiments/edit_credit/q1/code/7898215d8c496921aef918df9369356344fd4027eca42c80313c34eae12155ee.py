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
    # Deterministic per-element float32 hash in [0,1) for the Bernoulli draw.
    # xorshift32 on an integer seed, then normalize to [0,1).
    seed = (offs + 1).to(tl.int32)
    s = seed * 1103515245 + 12345
    s = (s ^ (s >> 16)).to(tl.int32)
    s = (s * 2246822519).to(tl.int32)
    s = (s ^ (s >> 13)).to(tl.int32)
    s = (s * 3266489917).to(tl.int32)
    s = (s ^ (s >> 16)).to(tl.int32)
    u = (s & 0x7FFFFFFF).to(tl.float32) * (1.0 / 2147483648.0)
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
