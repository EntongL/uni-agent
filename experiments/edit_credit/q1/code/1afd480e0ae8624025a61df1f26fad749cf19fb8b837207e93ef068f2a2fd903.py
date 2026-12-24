import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(x_ptr, out_ptr, M, N, S,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    offs_n = tl.arange(0, BLOCK_N)
    # load row of shape [N], sum over S dim already reduced: x is [M, S]
    # Actually x passed in is the sum result [M, S]
    vals = tl.load(x_ptr + row * S + offs_n, mask=offs_n < S, other=float('-inf'))
    # softmax over the S (last) dim
    v = vals
    v = tl.exp(v - tl.max(v, axis=0))
    denom = tl.sum(v, axis=0)
    res = v / denom
    # tril: keep where col index <= row index
    out = tl.where(offs_n <= row, res, 0.0)
    tl.store(out_ptr + row * S + offs_n, out, mask=offs_n < S)


@triton.jit
def _sum_kernel(x_ptr, out_ptr, M, S, N, BLOCK_S: tl.constexpr):
    row = tl.program_id(0)
    offs_s = tl.arange(0, BLOCK_S)
    acc = tl.zeros([BLOCK_S], dtype=tl.float32)
    for i in range(0, N):
        vals = tl.load(x_ptr + (row * N + i) * S + offs_s, mask=offs_s < S, other=0.0)
        acc += vals
    tl.store(out_ptr + row * S + offs_s, acc, mask=offs_s < S)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # sum over dim=self.num_dims
        # input is [16, 32, 64], num_dims=2 -> sum over last dim -> [16, 32]
        # general: result has one fewer dim
        ndim = x.dim()
        in_dims = list(shape)
        out_shape = in_dims[:self.num_dims] + in_dims[self.num_dims + 1:]
        M = 1
        for d in out_shape:
            M *= d
        S = in_dims[self.num_dims]
        N = in_dims[self.num_dims]  # size of reduced dim
        # M is number of rows in output, each row has S elements
        # Wait: out_shape removes dim self.num_dims. The remaining last dim is S?
        # Let's recompute: for [16,32,64] num_dims=2: out=[16,32], M=512, S=32, N=64
        # General approach: flatten to 2D [M, S] where S is the last dim of output
        out_last = out_shape[-1]
        M = M  # total rows
        # We need: reduced dim size = in_dims[self.num_dims], and the output's
        # last dim = out_shape[-1]. The softmax is over dim=-1 of the summed result.
        # summed result shape = out_shape. softmax over last dim = out_shape[-1].
        # So each "row" of the summed result is out_shape[-1] wide, and there are
        # (prod(out_shape) / out_shape[-1]) rows.
        S = out_last
        rows = M // S
        # reduced dim size
        redim = in_dims[self.num_dims]

        summed = torch.empty((rows, S), dtype=torch.float32, device=x.device)
        out = torch.empty((rows, S), dtype=torch.float32, device=x.device)

        BLOCK_S = triton.next_power_of_2(S)
        _sum_kernel[(rows,)](x, summed, rows, S, redim, BLOCK_S=BLOCK_S)
        _sum_softmax_tril_kernel[(rows,)](summed, out, rows, redim, S,
                                          BLOCK_M=triton.next_power_of_2(rows),
                                          BLOCK_N=BLOCK_S)
        return out.reshape(out_shape)
