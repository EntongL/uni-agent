import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rep_ilv_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles one source row r of x (row-major (M, N)).
    # out has shape (2*M, N); out[2*r, :] = out[2*r+1, :] = relu(x[r, :]).
    r = tl.program_id(0)
    base_src = x_ptr + r * N
    base_out = out_ptr + (2 * r) * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base_src + offs, mask=mask)
    xv = tl.maximum(x, 0.0)
    tl.store(base_out + offs, xv, mask=mask)
    tl.store(base_out + N + offs, xv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((2 * M, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_rep_ilv_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
