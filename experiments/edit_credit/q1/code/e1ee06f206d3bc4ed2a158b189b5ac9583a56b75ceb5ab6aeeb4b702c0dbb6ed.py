import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   stride_xm, stride_xk,
                   stride_wn, stride_wk,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    num_programs = tl.num_programs(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    for tile_id in range(0, tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N), num_programs):
        pid_m = tile_id // tl.cdiv(N, BLOCK_N)
        pid_n = tile_id % tl.cdiv(N, BLOCK_N)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            k_mask = (k + offs_k) < K
            x = tl.load(x_ptr + (pid_m * BLOCK_M + offs_m[:, None]) * stride_xm + (k + offs_k)[None, :] * stride_xk,
                        mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w = tl.load(w_ptr + (pid_n * BLOCK_N + offs_n[:, None]) * stride_wn + (k + offs_k)[None, :] * stride_wk,
                        mask=n_mask[:, None] & k_mask[None, :], other=0.0)
            acc += tl.dot(x, tl.trans(w))
        bias = tl.load(b_ptr + pid_n * BLOCK_N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]
        tl.store(out_ptr + (pid_m * BLOCK_M + offs_m[:, None]) * N + (pid_n * BLOCK_N + offs_n[None, :]),
                 acc.to(out_ptr.dtype.element_ty),
                 mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _sigmoid_kernel(x_ptr, out_ptr, n_elements,
                    BLOCK: tl.constexpr):
    num_programs = tl.num_programs(0)
    for tile_id in range(0, tl.cdiv(n_elements, BLOCK), num_programs):
        offs = tile_id * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.sigmoid(x)
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sigmoid_prod_kernel(x_ptr, out_ptr, M, N,
                         BLOCK_N: tl.constexpr):
    num_programs = tl.num_programs(0)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    for tile_id in range(0, M, num_programs):
        x = tl.load(x_ptr + tile_id * N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        y = tl.sigmoid(x)
        prod = tl.exp(tl.sum(tl.log(y + 1e-38), axis=0))
        tl.store(out_ptr + tile_id, prod.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def _linear(self, x, layer):
        w = layer.weight
        b = layer.bias
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (256,)
        _linear_kernel[grid](
            x, w, b, out,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out

    def _sigmoid(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (256,)
        _sigmoid_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

    def _sigmoid_prod(self, x):
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        grid = (256,)
        _sigmoid_prod_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out

    def forward(self, x):
        h1 = self._linear(x, self.fc1)
        h1 = self._sigmoid(h1)
        h2 = self._linear(h1, self.fc2)
        out = self._sigmoid_prod(h2)
        return out
