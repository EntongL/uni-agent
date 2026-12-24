import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(x_ptr, out_ptr, rows, S, N,
                              BLOCK_S: tl.constexpr):
    row = tl.program_id(0)
    # 2D row index within the last two dims (for tril diagonal)
    row_2d = row % S
    offs_s = tl.arange(0, BLOCK_S)
    # x is [rows, N, S]; sum over the middle (N) dim -> [rows, S]
    acc = tl.zeros([BLOCK_S], dtype=tl.float32)
    for i in range(0, N):
        vals = tl.load(x_ptr + (row * N + i) * S + offs_s, mask=offs_s < S, other=0.0)
        acc += vals
    # softmax over S (last) dim
    v = tl.exp(acc - tl.max(acc, axis=0))
    denom = tl.sum(v, axis=0)
    res = v / denom
    # tril on the 2D [16, 32] output: keep where col <= 2d_row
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
        BLOCK_S = triton.next_power_of_2(S)
        _sum_softmax_tril_kernel[(rows,)](x, out, rows, S, N, BLOCK_S=BLOCK_S)
        return out.reshape(out_shape)
