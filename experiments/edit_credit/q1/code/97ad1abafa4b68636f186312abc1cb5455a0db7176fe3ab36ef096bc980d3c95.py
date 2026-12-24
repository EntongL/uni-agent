import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_kernel(X, Out, divisor,
                      M, N,
                      shift_m, shift_n,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)

    # output linear index -> (i, j)
    i = offs // N
    j = offs % N

    # roll dim 0 by shift_m: out[i,j] = in[(i - shift_m) % M, j]
    # roll dim 1 by shift_n: out[i,j] = in[i, (j - shift_n) % N]
    src_i = (i - shift_m) % M
    src_j = (j - shift_n) % N

    src_idx = src_i * N + src_j
    x_val = tl.load(X + src_idx, mask=mask)

    # fmod(a, b) = a - floor(a / b) * b  (for positive b, matches torch.fmod)
    # torch.fmod is truncation-based: fmod(a,b) = a - trunc(a/b)*b
    q = (x_val / divisor).to(tl.int32).to(tl.float32)
    result = x_val - q * divisor

    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        M, N = x.shape[0], x.shape[1]
        shift_m = self.shifts[0]
        shift_n = self.shifts[1]

        out = torch.empty_like(x)
        total = M * N
        BLOCK_SIZE = triton.next_power_of_2(max(1, min(total, 1024)))
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _fmod_roll_kernel[grid](x, out, self.divisor, M, N,
                                shift_m, shift_n, BLOCK_SIZE=BLOCK_SIZE)
        return out
