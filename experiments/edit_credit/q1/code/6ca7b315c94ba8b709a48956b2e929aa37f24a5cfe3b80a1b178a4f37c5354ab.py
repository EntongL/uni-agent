import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, out_ptr, S, N, BLOCK_S: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    row_2d = row % S
    offs_s = tl.arange(0, BLOCK_S)
    offs_n = tl.arange(0, BLOCK_N)
    mask = (offs_s < S)[:, None] & (offs_n < N)[None, :]
    vals = tl.load(x_ptr + row * S * N + offs_s[:, None] * N + offs_n[None, :],
                   mask=mask, other=0.0)
    acc = tl.sum(vals, axis=1)
    v = tl.exp(acc - tl.max(acc, axis=0))
    res = v / tl.sum(v, axis=0)
    out = tl.where(offs_s <= row_2d, res, 0.0)
    tl.store(out_ptr + row * S + offs_s, out, mask=offs_s < S)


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
        out = torch.empty((rows, S), dtype=torch.float32, device=x.device)
        _fused_kernel[(rows,)](x, out, S, N,
                               BLOCK_S=triton.next_power_of_2(S),
                               BLOCK_N=triton.next_power_of_2(N))
        return out.reshape(out_shape)
