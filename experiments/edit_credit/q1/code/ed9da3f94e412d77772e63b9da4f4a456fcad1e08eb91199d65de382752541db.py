import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_topk_sorted_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xn,
    stride_om,
    stride_ok,
    BLOCK_SIZE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    mask_n = offs_n < N
    base = x_ptr + pid_m * stride_xm
    x = tl.load(base + offs_n * stride_xn, mask=mask_n, other=float('-inf'))
    mx = tl.max(x, 0)
    e = tl.exp(x - mx)
    s = tl.sum(e, 0)
    ls = (x - mx) - tl.log(s)

    work = tl.where(mask_n, ls, float('-inf'))
    for kk in tl.range(0, K):
        mxv = tl.max(work, 0)
        am = tl.argmax(work, 0)
        tl.store(out_ptr + pid_m * stride_om + kk * stride_ok, mxv)
        work = tl.where(offs_n == am, float('-inf'), work)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        N = C * H * W
        K = self.k
        out_shape = (B, K, H, W)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        out = out.view(B, K, H * W)
        xv = x.view(B, N)

        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        grid = (B,)
        _logsoftmax_topk_sorted_kernel[grid](
            xv, out, B, N, K,
            xv.stride(0), xv.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(B, K, H, W)
