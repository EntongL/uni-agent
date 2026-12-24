import torch
import triton
import triton.language as tl


@triton.jit
def _fused_sum_softmax_tril(x_ptr, out_ptr, S, N, BLOCK_S: tl.constexpr):
    row = tl.program_id(0)
    row_2d = row % S
    offs = tl.arange(0, BLOCK_S)
    acc = tl.zeros([BLOCK_S], dtype=tl.float32)
    for i in range(0, N):
        acc += tl.load(x_ptr + row * S * N + offs * N + i, mask=offs < S, other=0.0)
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
        out = torch.empty((rows, S), dtype=torch.float32, device=x.device)
        _fused_sum_softmax_tril[(rows,)](x, out, S, N, BLOCK_S=triton.next_power_of_2(S))
        return out.reshape(out_shape)
