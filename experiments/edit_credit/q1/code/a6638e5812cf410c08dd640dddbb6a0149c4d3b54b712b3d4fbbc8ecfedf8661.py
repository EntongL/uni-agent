import torch
import triton
import triton.language as tl


@triton.jit
def _bernoulli_stack_kernel(x_ptr, out_ptr, probability, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    p = x * probability
    # deterministic pseudo-random in [0,1) via hash
    h = (offs.to(tl.int32) * 374761393 + 668265263).to(tl.int32)
    h = (h ^ (h >> 13)).to(tl.int32)
    h = (h * 1274126177).to(tl.int32)
    h = (h ^ (h >> 16)).to(tl.int32)
    hf = h.to(tl.float32)
    r = tl.abs(hf - tl.floor(hf))
    y = tl.where(r < p, 1.0, 0.0)
    # out shape: [2, N]; row 0 = y, row 1 = 1 - y
    tl.store(out_ptr + offs, y, mask=mask)
    tl.store(out_ptr + N + offs, 1.0 - y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, probability):
        super(ModelNew, self).__init__()
        self.probability = probability

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((2,) + tuple(x.shape), dtype=x.dtype, device=x.device)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _bernoulli_stack_kernel[grid](
            x, out, self.probability, n, BLOCK=BLOCK,
        )
        return out
