import torch
import torch.nn
import triton
import triton.language as tl


@triton.jit
def _cos_dim1_kernel(x_ptr, idx_ptr, out_ptr, N, M, K, eps, BLOCK_M: tl.constexpr):
    r = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    cols = tl.load(idx_ptr + offs_m, mask=mask_m, other=0)
    vals = tl.load(x_ptr + r * K + cols, mask=mask_m, other=0.0)
    sq = vals * vals
    ss = tl.sum(tl.where(mask_m, sq, 0.0), 0)
    norm = tl.sqrt(ss)
    ne = tl.maximum(norm, eps)
    res = ss / (ne * ne)
    tl.store(out_ptr + r, res)


@triton.jit
def _cos_dim0_kernel(x_ptr, idx_ptr, out_ptr, N, M, K, eps, BLOCK_K: tl.constexpr):
    r = tl.program_id(0)
    src_row = tl.load(idx_ptr + r)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    vals = tl.load(x_ptr + src_row * K + offs_k, mask=mask_k, other=0.0)
    sq = vals * vals
    ss = tl.sum(tl.where(mask_k, sq, 0.0), 0)
    norm = tl.sqrt(ss)
    ne = tl.maximum(norm, eps)
    res = ss / (ne * ne)
    tl.store(out_ptr + r, res)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.index = torch.nn.Parameter(index, requires_grad=False)
        self.dim = dim

    def forward(self, x):
        idx = self.index
        dim = self.dim
        eps = 1e-8
        x2 = x.contiguous()
        N, K = x2.shape
        M = idx.numel()
        dev = x2.device
        if dim == 1:
            out = torch.empty((N,), device=dev, dtype=x2.dtype)
            BM = triton.next_power_of_2(max(M, 1))
            _cos_dim1_kernel[(N,)](x2, idx, out, N, M, K, eps, BLOCK_M=BM)
        else:
            out = torch.empty((M,), device=dev, dtype=x2.dtype)
            BK = triton.next_power_of_2(max(K, 1))
            _cos_dim0_kernel[(M,)](x2, idx, out, N, M, K, eps, BLOCK_K=BK)
        return out
