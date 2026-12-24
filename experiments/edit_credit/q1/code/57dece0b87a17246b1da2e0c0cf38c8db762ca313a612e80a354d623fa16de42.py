import torch
import triton
import triton.language as tl


@triton.jit
def _gather_flip_kernel(input_ptr, idx_ptr, out_ptr,
                         M, N,
                         DIM: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // N
    n = pid % N
    if DIM == 0:
        src_m = M - 1 - m
        src_n = n
        idx = tl.load(idx_ptr + src_m * N + src_n)
        val = tl.load(input_ptr + idx * N + src_n)
    else:
        src_m = m
        src_n = N - 1 - n
        idx = tl.load(idx_ptr + src_m * N + src_n)
        val = tl.load(input_ptr + src_m * N + idx)
    tl.store(out_ptr + m * N + n, val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, input_tensor, gather_indices):
        out = torch.empty_like(input_tensor)
        M, N = input_tensor.shape
        grid = (M * N,)
        _gather_flip_kernel[grid](
            input_tensor, gather_indices, out,
            M, N,
            DIM=self.dim,
        )
        return out
