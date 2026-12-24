import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(X, OUT, M, N, B, SD: tl.constexpr):
    """
    One Triton program per reduction line; each program performs exactly one
    softmax over a whole axis of the (M, N) input and emits one scalar, so a
    single launch produces the full output vector.

    SD == 0:
        Softmax over the M axis (axis 0).  OUT is [M]; OUT[c] counts the
        positive entries of column c over the entire M axis.
    SD == 1:
        Softmax over the N axis (axis 1).  OUT is [N]; OUT[r] counts the
        positive entries of row r over the entire N axis.

    Both SD values are handled by the same scalar-per-program body; SD only
    selects which axis is the softmax axis and therefore the output axis.
    """
    b = tl.program_id(0)

    if SD == 0:
        # Column b: softmax over M axis, count positives over M axis.
        offs_m = tl.arange(0, B)
        v = tl.load(X + offs_m * N + b)          # [B]
        smax = tl.max(v)
        e = tl.exp(v - smax)
        denom = tl.sum(e)
        sm = e / denom                            # [B]
        cnt = tl.sum((sm > 0).to(tl.int64))
        tl.store(OUT + b, cnt)
    else:
        # Row b: softmax over N axis, count positives over N axis.
        offs_n = tl.arange(0, B)
        v = tl.load(X + b * N + offs_n)          # [B]
        smax = tl.max(v)
        e = tl.exp(v - smax)
        denom = tl.sum(e)
        sm = e / denom                            # [B]
        cnt = tl.sum((sm > 0).to(tl.int64))
        tl.store(OUT + b, cnt)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        # x is a 2D tensor of shape (M, N); SD/CD are ints in {0, 1}.
        # The count_nonzero output axis is the axis opposite the softmax axis,
        # so the result has M slots when SD == 0 and N slots when SD == 1.
        x = x.contiguous()
        M, N = x.shape
        SD = int(self.input_size)

        if SD == 0:
            OUT = torch.empty(M, device=x.device, dtype=torch.int64)
            _softmax_count_nonzero_kernel[(M,)](x, OUT, M, N, triton.next_power_of_2(M), SD)
        else:
            OUT = torch.empty(N, device=x.device, dtype=torch.int64)
            _softmax_count_nonzero_kernel[(N,)](x, OUT, M, N, triton.next_power_of_2(N), SD)
        return OUT


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
