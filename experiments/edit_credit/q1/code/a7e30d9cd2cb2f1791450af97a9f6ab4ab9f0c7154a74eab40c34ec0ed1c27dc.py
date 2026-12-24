import torch
import triton
import triton.language as tl


@triton.jit
def _sum_reduce_kernel(x_ptr, sum_ptr, S, N, BLOCK_S: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_s = tl.arange(0, BLOCK_S)
    offs_n = tl.arange(0, BLOCK_N)
    mask_s = (offs_s < S)[:, None]
    mask_n = (offs_n < N)[None, :]
    vals = tl.load(x_ptr + row * S * N + offs_s[:, None] * N + offs_n[None, :],
                   mask=mask_s & mask_n, other=0.0)
    acc = tl.sum(vals, axis=1)
    tl.store(sum_ptr + row * S + offs_s, acc, mask=offs_s < S)


@triton.jit
def _softmax_tril_kernel(sum_ptr, out_ptr, S, BLOCK_S: tl.constexpr):
    row = tl.program_id(0)
    row_2d = row % S
    offs = tl.arange(0, BLOCK_S)
    acc = tl.load(sum_ptr + row * S + offs, mask=offs < S, other=float('-inf'))
    v = tl.exp(acc - tl.max(acc, axis=0))
    res = v / tl.sum(v, axis=0)
    out = tl.where(offs <= row_2d, res, 0.0)
    tl.store(out_ptr + row * S + offs, out, mask=offs < S)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        in_dims = list(x.shape)
        out_shape = in_dims[:self.num_dims] + in_dims[self.num_dims + 1:]
        S = out_shape[-1]
        rows = 1
        for d in out_shape[:-1]:
            rows *= d
        N = in_dims[self.num_dims]
        buf = torch.empty((rows, S), dtype=torch.float32, device=x.device)
        out = torch.empty((rows, S), dtype=torch.float32, device=x.device)
        BS = triton.next_power_of_2(S)
        BN = triton.next_power_of_2(N)
        _sum_reduce_kernel[(rows,)](x, buf, S, N, BLOCK_S=BS, BLOCK_N=BN)
        _softmax_tril_kernel[(rows,)](buf, out, S, BLOCK_S=BS)
        return out.reshape(out_shape)
