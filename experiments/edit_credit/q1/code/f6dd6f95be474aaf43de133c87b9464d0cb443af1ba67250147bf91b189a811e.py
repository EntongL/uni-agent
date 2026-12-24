import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_linear_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(out_features, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < batch_size
    n_mask = offs_n < out_features

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, in_features, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < in_features
        a = tl.load(x_ptr + offs_m[:, None] * in_features + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * in_features + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
        acc += bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * out_features + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.weight = torch.empty(out_features, in_features)
        self.bias_param = torch.empty(out_features) if bias else None
        self._init_params()

    def _init_params(self):
        with torch.no_grad():
            torch.nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
            bound = (1.0 / self.in_features) ** 0.5
            if self.bias:
                torch.nn.init.uniform_(self.bias_param, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        batch_size = shape[0]
        in_features = self.in_features
        out_features = self.out_features
        flat = x.reshape(batch_size, in_features)
        out = torch.empty((batch_size, out_features), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(batch_size, BLOCK_M) * triton.cdiv(out_features, BLOCK_N),)
        _flatten_linear_kernel[grid](
            flat, self.weight, self.bias_param, out,
            batch_size, in_features, out_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            HAS_BIAS=self.bias,
        )
        return out.reshape(shape[0], out_features)
