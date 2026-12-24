import torch
import triton
import triton.language as tl


@triton.jit
def _gather_flip_kernel(input_ptr, idx_ptr, out_ptr,
                         M, N,
                         DIM: tl.constexpr):
    if DIM == 0:
        m = tl.program_id(0)
        n = tl.program_id(1)
        src_m = M - 1 - m
        idx = tl.load(idx_ptr + src_m * N + n)
        val = tl.load(input_ptr + idx * N + n)
        tl.store(out_ptr + m * N + n, val)
    else:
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
            M, N,
            DIM=self.dim,
        )
        return out
