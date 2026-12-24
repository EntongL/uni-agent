import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_off = k0 + offs_k
        k_mask = k_off < K
        a = tl.load(x_ptr + offs_m[:, None] * stride_xm + k_off[None, :] * stride_xk,
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # W is [N, K]; we want [K, BN]
        b = tl.load(w_ptr + offs_n[None, :] * stride_wn + k_off[:, None] * stride_wk,
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc += bias[None, :]

    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             out, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _selu_threshold_kernel(
    x_ptr, out_ptr, n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # SELU: scale * max(alpha*x, x)
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772840177697317666
    y = tl.where(x > 0, scale * x, scale * alpha * (tl.exp(x) - 1.0))
    # Threshold(0.0, 0.0): out = input if input > 0 else 0.0
    y = tl.where(y > 0.0, y, 0.0)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.w1 = torch.randn(hidden_size, input_size, dtype=torch.float32) * (1.0 / (input_size ** 0.5))
        self.b1 = torch.zeros(hidden_size, dtype=torch.float32)
        self.w2 = torch.randn(output_size, hidden_size, dtype=torch.float32) * (1.0 / (hidden_size ** 0.5))
        self.b2 = torch.zeros(output_size, dtype=torch.float32)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N1 = self.hidden_size
        N2 = self.output_size

        h1 = torch.empty((M, N1), dtype=x.dtype, device=x.device)
        BM, BN, BK = 16, 16, 16
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _linear_kernel[grid1](
            x, self.w1, self.b1, h1,
            M, N1, K,
            x.stride(0), x.stride(1),
            self.w1.stride(0), self.w1.stride(1),
            h1.stride(0), h1.stride(1),
            BM=BM, BN=BN, BK=BK,
        )

        h2 = torch.empty((M, N1), dtype=x.dtype, device=x.device)
        n_elem = M * N1
        BLOCK = 256
        grid2 = (triton.cdiv(n_elem, BLOCK),)
        _selu_threshold_kernel[grid2](h1, h2, n_elem, BLOCK=BLOCK)

        out = torch.empty((M, N2), dtype=x.dtype, device=x.device)
        grid3 = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _linear_kernel[grid3](
            h2, self.w2, self.b2, out,
            M, N2, N1,
            h2.stride(0), h2.stride(1),
            self.w2.stride(0), self.w2.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BK=BK,
        )
        return out
