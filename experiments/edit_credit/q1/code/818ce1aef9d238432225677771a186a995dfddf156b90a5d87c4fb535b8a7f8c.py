import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_sigmoid_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask)
        isnan = tl.math.isnan(x).to(x.dtype)
        s = tl.sigmoid(isnan)
        tl.store(out_ptr + idx, s, mask=mask)


@triton.jit
def _linear_kernel(a_ptr, w_ptr, b_ptr, out_ptr,
                   M, K, N, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, w)
    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :].to(tl.float32)
    out = tl.sigmoid(acc).to(a_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _sigmoid_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask)
        s = tl.sigmoid(x.to(tl.float32))
        tl.store(out_ptr + idx, s.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        dev = x.device
        M, K = x.shape
        hidden = self.fc1.weight.shape[0]
        out_size = self.fc2.weight.shape[0]

        x_f32 = x.to(torch.float32)
        isnan_sig = torch.empty_like(x_f32)
        _isnan_sigmoid_kernel[(256,)](x_f32, isnan_sig, M * K, BLOCK=256)

        h1 = torch.empty((M, hidden), device=dev, dtype=torch.float32)
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(hidden, 16))](
            isnan_sig, self.fc1.weight, self.fc1.bias, h1,
            M, K, hidden, BLOCK_M=16, BLOCK_K=16, BLOCK_N=16)

        h1_sig = torch.empty_like(h1)
        _sigmoid_kernel[(256,)](h1, h1_sig, M * hidden, BLOCK=256)

        out = torch.empty((M, out_size), device=dev, dtype=torch.float32)
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(out_size, 16))](
            h1_sig, self.fc2.weight, self.fc2.bias, out,
            M, hidden, out_size, BLOCK_M=16, BLOCK_K=16, BLOCK_N=16)

        return out.to(x.dtype)
