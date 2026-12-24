import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, index_ptr, out_ptr,
                             M, K, index_size,
                             BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    idx = tl.load(index_ptr + offs_n)

    a_ptr = x_ptr + offs_m[:, None] * K + offs_n[None, :]
    b_ptr = x_ptr + offs_m[:, None] * K + (K // 2 + offs_n[None, :])

    a = tl.load(a_ptr)
    b = tl.load(b_ptr)

    res = a * tl.sigmoid(b)

    out_ptr = out_ptr + offs_m[:, None] * index_size + idx[None, :]
    tl.store(out_ptr, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        index_size = self.index_size
        out = torch.empty((M, index_size), dtype=x.dtype, device=x.device)

        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(index_size, BN))
        _glu_index_select_kernel[grid](x, self.index, out, M, K, index_size, BM=BM, BN=BN)
        return out
