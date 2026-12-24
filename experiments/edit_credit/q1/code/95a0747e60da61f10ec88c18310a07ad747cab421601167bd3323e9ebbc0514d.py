import torch
import torch.nn as nn
import triton
import triton.language as tl

# Module-level shape constants mirrored from the reference operator:
#   x -> Sigmoid -> Linear(input_size, input_size) -> + self.bias
input_size = 64
bias_shape = (input_size,)


@triton.jit
def _bias_add_kernel(
    Yp,    # [M, N] contiguous
    BP,    # [N]
    Op,    # [M, N] contiguous
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    optr = Op + rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    yv = tl.load(optr, mask=mask, other=0.0)
    bv = tl.load(BP + rn, mask=rn < N, other=0.0)
    tl.store(optr, yv + bv[None, :], mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size=input_size, bias_shape=bias_shape):
        super().__init__()
        if not torch.is_tensor(bias_shape):
            try:
                bs = tuple(int(v) for v in bias_shape)
            except Exception:
                bs = (int(input_size),)
        self.in_size = int(input_size)
        self.bias_shape = bs
        # Real nn modules / parameters mirroring the reference structure exactly.
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(self.in_size, self.in_size)
        self.bias = nn.Parameter(torch.randn(bs))

    def forward(self, x):
        x = self.sigmoid(x)          # Sigmoid
        x = self.linear(x)           # Linear(input_size, input_size)
        M, N = x.shape
        BM = 64
        BN = max(16, triton.next_power_of_2(N))
        out = torch.empty_like(x)
        _bias_add_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, self.bias, out, M, N, BM=BM, BN=BN)
        return out                   # + self.bias applied in the Triton kernel


def get_inputs():
    return [torch.randn(16, input_size)]


def get_init_inputs():
    return [input_size, bias_shape]
