import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    buf_ptr,
    M,
    K,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # out_buf = GELU(x @ W^T + b)
    # x: (M, K), W: (N, K), b: (N,), buf: (M, N)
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

        # GELU (erf form)
        g = acc * 0.5 * (1.0 + tl.erf(acc * 0.7071067811865476))

        tl.store(
            buf_ptr + offs_m[:, None] * N + offs_n[None, :],
            g.to(buf_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


@triton.jit
def _normalize_kernel(
    buf_ptr,
    out_ptr,
    N,
    p,
    BLOCK: tl.constexpr,
):
    # out[m, :] = buf[m, :] / (sum(buf[m,:]^p))^(1/p)
    # norm = exp((1/p) * log(sum(exp(p*log|v|))))  (GELU >= 0 so |v| == v)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(buf_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    denom = tl.exp((1.0 / p) * tl.log(tl.sum(tl.exp(p * tl.log(v)))))
    out = v / denom
    tl.store(
        out_ptr + row * N + offs,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.input_size = input_size
        self.embedding_dim = embedding_dim
        self.p = p
        self.weight = nn.Parameter(torch.empty(embedding_dim, input_size, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(embedding_dim, dtype=torch.float32))
        k = 1.0 / (input_size ** 0.5)
        torch.nn.init.uniform_(self.weight, -k, k)
        torch.nn.init.uniform_(self.bias, -k, k)

    def forward(self, x):
        M, K = x.shape
        N = self.embedding_dim
        dev = x.device
        buf = torch.empty((M, N), dtype=x.dtype, device=dev)
        out = torch.empty((M, N), dtype=x.dtype, device=dev)
        if M == 0 or N == 0 or K == 0:
            return out

        BM = 32
        BN = 32
        BK = 32
        _linear_gelu_kernel[(256,)](
            x,
            self.weight,
            self.bias,
            buf,
            M,
            K,
            N,
            BM=BM,
            BN=BN,
            BK=BK,
        )
        BLOCK = triton.next_power_of_2(N)
        _normalize_kernel[(M,)](
            buf,
            out,
            N,
            self.p,
            BLOCK=BLOCK,
        )
        return out
