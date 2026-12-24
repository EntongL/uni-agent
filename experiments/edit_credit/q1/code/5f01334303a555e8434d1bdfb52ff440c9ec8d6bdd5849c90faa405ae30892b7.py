import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    M,
    K,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # out = x @ W^T + b ; x: (M, K), W: (N, K), b: (N,), out: (M, N)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_n = tl.cdiv(N, BN)

    for tile in range(pid, M * num_n, npg):
        pid_m = tile // num_n
        pid_n = tile % num_n

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < K
            x = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                w_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(x, tl.trans(w))

        bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

        out = acc.to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            out,
            mask=mask_m[:, None] & mask_n[None, :],
        )


@triton.jit
def _tan_clamp_kernel(
    x_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    # out = minimum(tan(x), 0.5) ; tan computed as sin/cos
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for start in range(pid * BLOCK, numel, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.minimum(tl.sin(x) / tl.cos(x), 0.5)
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def _init_linear(weight, bias):
    k = 1.0 / (weight.shape[1] ** 0.5)
    torch.nn.init.uniform_(weight, -k, k)
    torch.nn.init.uniform_(bias, -k, k)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1_weight = nn.Parameter(torch.empty(hidden_size, input_size, dtype=torch.float32))
        self.fc1_bias = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.fc2_weight = nn.Parameter(torch.empty(input_size, hidden_size, dtype=torch.float32))
        self.fc2_bias = nn.Parameter(torch.empty(input_size, dtype=torch.float32))
        _init_linear(self.fc1_weight, self.fc1_bias)
        _init_linear(self.fc2_weight, self.fc2_bias)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        BM = 32
        BN = 32
        BK = 32
        grid = (256,)

        h1 = torch.empty((M, H), dtype=x.dtype, device=x.device)
        if M > 0 and H > 0 and K > 0:
            _linear_kernel[grid](
                x,
                self.fc1_weight,
                self.fc1_bias,
                h1,
                M,
                K,
                H,
                BM=BM,
                BN=BN,
                BK=BK,
            )

        h2 = torch.empty_like(h1)
        numel = h1.numel()
        BLOCK = 256
        if numel > 0:
            _tan_clamp_kernel[grid](h1, h2, numel, BLOCK=BLOCK)

        out = torch.empty((M, K), dtype=x.dtype, device=x.device)
        if M > 0 and K > 0 and H > 0:
            _linear_kernel[grid](
                h2,
                self.fc2_weight,
                self.fc2_bias,
                out,
                M,
                H,
                K,
                BM=BM,
                BN=BN,
                BK=BK,
            )
        return out
