import torch
import triton
import triton.language as tl


@triton.jit
def _sum_kernel(
    x_ptr,
    out_ptr,
    M,                          # length along the reduction dim
    K,                          # number of non-reduction output elements
    BM: tl.constexpr,           # block size along reduction dim
    BK: tl.constexpr,           # block size along output dim
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)

    m_mask = offs_m < M
    k_mask = offs_k < K

    ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    mask = m_mask[:, None] & k_mask[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)

    acc = tl.sum(x, 0)  # (BK,)

    out_ptrs = out_ptr + offs_k
    tl.store(out_ptrs, acc, mask=k_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        if dim < 0:
            dim = x.dim() + dim
        M = x.shape[dim]
        K = x.numel() // M
        x = x.contiguous()

        out = torch.empty((K,), dtype=x.dtype, device=x.device)

        BM = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(K, BK))
        _sum_kernel[grid](x, out, M, K, BM, BK)
        return out
