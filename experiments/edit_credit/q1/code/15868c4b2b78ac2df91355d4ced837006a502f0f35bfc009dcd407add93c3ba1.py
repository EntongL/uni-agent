import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowwise_kernel(
    C, Out,
    N,
    BN: tl.constexpr,
):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BN)

    x = tl.load(C + row * N + offs_n).to(tl.float32)
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    lse = x_max + tl.log(tl.sum(e, 0))

    logsm = x - lse
    sig = tl.sigmoid(logsm)
    hs = sig * 0.2 + 0.5
    hs = tl.minimum(tl.maximum(hs, 0.0), 1.0)

    tl.store(Out + row * N + offs_n, hs.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.hidden_size

        # Linear in fp32 (matches reference NPU GEMM numerics exactly)
        C = self.fc1(x)

        Out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        _rowwise_kernel[(M,)](C, Out, N, BN=N)
        return Out
