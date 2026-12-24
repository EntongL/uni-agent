import torch
import triton
import triton.language as tl


@triton.jit
def _gather_flip_kernel(input_ptr, idx_ptr, out_ptr,
                         dim, M, N,
                         BLOCK: tl.constexpr):
    # input: (M, N), idx: (M, N), out: (M, N)
    # gather along dim, then flip along dim
    if dim == 0:
        # out[m, n] = input[idx[m, n], n] flipped along dim 0
        # flip along dim 0: out[m, n] = gathered[M-1-m, n]
        # gathered[i, n] = input[idx[i, n], n]
        # so out[m, n] = input[idx[M-1-m, n], n]
        m = tl.program_id(0)
        n = tl.program_id(1)
        src_m = M - 1 - m
        idx = tl.load(idx_ptr + src_m * N + n)
        val = tl.load(input_ptr + idx * N + n)
        tl.store(out_ptr + m * N + n, val)
    else:
        # dim == 1
        # gathered[m, n] = input[m, idx[m, n]]
        # flip along dim 1: out[m, n] = gathered[m, N-1-n]
        # = input[m, idx[m, N-1-n]]
        m = tl.program_id(0)
        n = tl.program_id(1)
        src_n = N - 1 - n
        idx = tl.load(idx_ptr + m * N + src_n)
        val = tl.load(input_ptr + m * N + idx)
        tl.store(out_ptr + m * N + n, val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, input_tensor, gather_indices):
        out = torch.empty_like(input_tensor)
        M, N = input_tensor.shape
        grid = (M, N)
        _gather_flip_kernel[grid](
            input_tensor, gather_indices, out,
            self.dim, M, N,
            BLOCK=1,
        )
        return out
