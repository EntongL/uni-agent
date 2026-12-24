import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_scatter_kernel(
    x_ptr, idx_ptr, src_ptr, out_ptr,
    M, N,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    x_row = x_ptr + row * N
    x = tl.load(x_row + offs_n, mask=mask_n, other=0.0)
    sp = tl.log(1.0 + tl.exp(x))

    # scatter along dim=1: for each column c, if any k has idx[row,k]==c,
    # out[row,c] = src[row, last such k]; else out[row,c] = sp[row,c]
    last_k = tl.full((BLOCK_N,), -1, tl.int32)
    for k in tl.static_range(K):
        ik = tl.load(idx_ptr + row * K + k)
        hit = (offs_n == ik)
        last_k = tl.where(hit, k, last_k)

    # val[c] = src[row, last_k[c]] via masked sum over k
    val = tl.zeros((BLOCK_N,), tl.float32)
    for k in tl.static_range(K):
        sk = tl.load(src_ptr + row * K + k)
        val += tl.where(last_k == k, sk, 0.0)

    out = tl.where(last_k >= 0, val, sp)
    tl.store(out_ptr + row * N + offs_n, out, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes, dim):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x, indices, src):
        x = x.contiguous()
        indices = indices.contiguous()
        src = src.contiguous()
        M, N = x.shape
        K = self.num_classes
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _softplus_scatter_kernel[(M,)](
            x, indices, src, out,
            M, N,
            K=K,
            BLOCK_N=BLOCK_N,
        )
        return out
