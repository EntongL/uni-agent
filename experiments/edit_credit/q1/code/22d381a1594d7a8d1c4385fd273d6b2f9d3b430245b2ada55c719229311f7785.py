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
    # out = x @ W^T + b ; x:(M,K) W:(N,K) b:(N,) out:(M,N)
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

        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


@triton.jit
def _sigmoid_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    # out = 1 / (1 + exp(-x))
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(in_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = 1.0 / (1.0 + tl.exp(-x))
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _prod_kernel(
    in_ptr,
    out_ptr,
    M,
    N,
    BLOCK: tl.constexpr,
):
    # out[m] = prod_n in[m, n] ; in:(M,N) out:(M,)
    # Compute via sum of logs then exp (tl.prod unavailable).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for m in range(pid, M, npg):
        acc = tl.zeros((1,), dtype=tl.float32)
        for n0 in range(0, N, BLOCK):
            offs_n = n0 + tl.arange(0, BLOCK)
            mask_n = offs_n < N
            v = tl.load(in_ptr + m * N + offs_n, mask=mask_n, other=1.0).to(tl.float32)
            v = tl.maximum(v, 1e-38)
            acc = acc + tl.sum(tl.log(v)).to(tl.float32)
        val = tl.max(acc, 0).to(tl.float32)
        tl.store(out_ptr + m, tl.exp(val).to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self._init_linear("fc1", input_size, hidden_size)
        self._init_linear("fc2", hidden_size, output_size)

    def _init_linear(self, name, in_f, out_f):
        k = 1.0 / (in_f ** 0.5)
        w = nn.Parameter(torch.empty(out_f, in_f, dtype=torch.float32))
        b = nn.Parameter(torch.empty(out_f, dtype=torch.float32))
        torch.nn.init.uniform_(w, -k, k)
        torch.nn.init.uniform_(b, -k, k)
        self.register_parameter(name + "_weight", w)
        self.register_parameter(name + "_bias", b)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        O = self.output_size
        dev = x.device
        dt = x.dtype

        h1 = torch.empty((M, H), dtype=dt, device=dev)
        s1 = torch.empty((M, H), dtype=dt, device=dev)
        h2 = torch.empty((M, O), dtype=dt, device=dev)
        s2 = torch.empty((M, O), dtype=dt, device=dev)
        out = torch.empty((M,), dtype=dt, device=dev)

        if M == 0:
            return out

        BM, BN, BK = 32, 32, 32
        grid = (256,)
        _linear_kernel[grid](
            x, self.fc1_weight, self.fc1_bias, h1, M, K, H,
            BM=BM, BN=BN, BK=BK,
        )
        _sigmoid_kernel[grid](h1, s1, M * H, BLOCK=256)
        _linear_kernel[grid](
            s1, self.fc2_weight, self.fc2_bias, h2, M, H, O,
            BM=BM, BN=BN, BK=BK,
        )
        _sigmoid_kernel[grid](h2, s2, M * O, BLOCK=256)
        _prod_kernel[grid](s2, out, M, O, BLOCK=128)
        return out
