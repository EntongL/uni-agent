import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, O, n_out, R, R2, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_ptr = tl.arange(0, BLOCK_SIZE)
    nblk = tl.cdiv(n_out, BLOCK_SIZE)
    for base in range(pid * BLOCK_SIZE, n_out, tl.num_programs(0) * BLOCK_SIZE):
        offs = base + block_ptr
        mask = offs < n_out
        # repeat_interleave(x, R2, dim=0) on x[R,D0,D1,D2] flattened:
        #   out[o] = x[(o // R2) % R]
        # (each of the R leading rows is expanded to R2 consecutive copies)
        src = (offs // R2) % R
        val = tl.load(X + src, mask=mask)
        tl.store(O + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        R, D0, D1, D2 = x.shape
        R2 = self.repeat_times
        out = torch.empty((R * R2, D0, D1, D2), device=x.device, dtype=x.dtype)

        n_out = out.numel()
        BLOCK_SIZE = 1024
        grid = 256  # fixed loop grid; each program tiles via tl.num_programs(0)
        _repeat_interleave_kernel[(grid,)](
            x, out, n_out, R, R2, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
