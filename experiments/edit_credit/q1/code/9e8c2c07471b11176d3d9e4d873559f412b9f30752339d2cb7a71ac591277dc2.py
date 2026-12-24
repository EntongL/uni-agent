import torch
import triton
import triton.language as tl


@triton.jit
def _fused_cnt_mul(X_ptr, M, N,
                   DIM: tl.constexpr,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_2d = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_vals = tl.load(x_ptrs, mask=mask_2d, other=0.0)
    if DIM == 0:
        counts = tl.sum((x_vals != 0).to(tl.int32), axis=0)
        res = x_vals * counts[None, :].to(x_vals.dtype)
    else:
        counts = tl.sum((x_vals != 0).to(tl.int32), axis=1)
        res = x_vals * counts[:, None].to(x_vals.dtype)
    tl.store(x_ptrs, res, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape[0], x.shape[1]
        dim = self.input_shape
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        _fused_cnt_mul[(1, 1)](x, M, N, DIM=dim, BLOCK_M=BM, BLOCK_N=BN)
        return x
