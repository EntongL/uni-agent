import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(
    X, W, OUT,
    M, N, K,
    BLOCK_SIZE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_k = tl.arange(0, K)
    offs_n = pid_n

    mask_m = offs_m < M

    ptrs = X + offs_m[:, None] * (N * K) + offs_n * K + offs_k[None, :]
    mask = mask_m[:, None] & (offs_k[None, :] < K)
    x = tl.load(ptrs, mask=mask)

    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    ex = tl.exp(2.0 * x)
    tanh_x = (ex - 1.0) / (ex + 1.0)

    a = tl.load(W + offs_n)

    # PReLU: x if x >= 0 else a * x
    y = tl.where(tanh_x >= 0, tanh_x, a * tanh_x)

    out_ptrs = OUT + offs_m[:, None] * (N * K) + offs_n * K + offs_k[None, :]
    tl.store(out_ptrs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        C = shape[1]
        K = shape[-1]
        # spatial rows before the last dim = product(shape[0]) * product(shape[2:-1])
        M = 1
        for s in shape[:1] + shape[2:-1]:
            M *= s
        N = C
        x2d = x.view(M, N, K)

        out = torch.empty_like(x2d)

        BLOCK_SIZE = 64
        grid = (triton.cdiv(M, BLOCK_SIZE), N)
        _tanh_prelu_kernel[grid](x2d, self.prelu.weight, out, M, N, K, BLOCK_SIZE=BLOCK_SIZE)

        return out.view(shape)
