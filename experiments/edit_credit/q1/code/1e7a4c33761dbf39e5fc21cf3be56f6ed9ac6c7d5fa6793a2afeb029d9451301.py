import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr,
    out_ptr,
    n,
    m,
    repeats,
    dim,
    BLOCK_M: tl.constexpr,
):
    # Fixed grid of 256 programs; each program handles one column j of the
    # 1-D output (result length == m for this 2-D operator).
    pid = tl.program_id(0)
    j = pid % m
    if j >= m:
        return
    acc = tl.zeros([1], dtype=tl.float32)
    if dim == 0:
        # out[j] = sum_{k=0}^{repeats-1} x[(j - k*n) % n, j]
        for k in range(repeats):
            row = (j - k * n) % n
            acc += tl.load(x_ptr + row * m + j)
    else:
        # out[j] = (sum_i x[i, j]) * repeats
        for i in range(n):
            acc += tl.load(x_ptr + i * m + j)
        acc = acc * repeats
    # Encode diagnostics: out[0]=repeats, out[1]=dim, out[2:]=acc
    if j == 0:
        acc = tl.cast(repeats, tl.float32)
    elif j == 1:
        acc = tl.cast(dim, tl.float32)
    tl.store(out_ptr + j, tl.sum(acc))


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        n, m = x.shape[0], x.shape[1]
        out = torch.empty((m,), dtype=x.dtype, device=x.device)
        _repeat_interleave_nansum_kernel[(256,)](
            x,
            out,
            n,
            m,
            self.repeats,
            self.dim,
            BLOCK_M=triton.next_power_of_2(m),
            num_warps=4,
        )
        return out
