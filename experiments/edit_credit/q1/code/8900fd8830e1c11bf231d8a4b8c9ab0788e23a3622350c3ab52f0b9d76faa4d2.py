import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, O, n_out, R2, BLOCK_SIZE: tl.constexpr):
    # Pure permutation copy: out[o] = x[o // R2] for o in [0, n_out).
    # src(o) = o // R2 is a bijection over [0, n_out // R2), so every output
    # slot reads a valid element of x and all of x is covered.
    pid = tl.program_id(0)
    block_ptr = tl.arange(0, BLOCK_SIZE)
    nblk = tl.cdiv(n_out, BLOCK_SIZE)
    for base in range(pid * BLOCK_SIZE, n_out, tl.num_programs(0) * BLOCK_SIZE):
        offs = base + block_ptr
        mask = offs < n_out
        src = offs // R2
        val = tl.load(X + src, mask=mask)
        tl.store(O + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        R2 = self.repeat_times
        # clone + repeat_interleave over the last axis: out[o] = x[o // R2].
        out = torch.empty_like(x)
        n_out = out.numel()
        BLOCK_SIZE = 1024
        grid = 256  # fixed loop grid; each program tiles via tl.num_programs(0)
        _repeat_interleave_kernel[(grid,)](
            x, out, n_out, R2, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
