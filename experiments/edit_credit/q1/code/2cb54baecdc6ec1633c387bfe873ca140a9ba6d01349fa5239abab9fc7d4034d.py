import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_linear_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    in_flat, out_features, batch,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = out_features // BLOCK_N
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BLOCK_M
    m_off = m_start + tl.arange(0, BLOCK_M)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_off < batch

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, in_flat, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + m_off[:, None] * in_flat + k_off[None, :],
                    mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptr + k_off[:, None] * out_features + n_off[None, :])
        acc += tl.dot(a, b)
    bias = tl.load(bias_ptr + n_off)
    acc += bias[None, :]
    tl.store(out_ptr + m_off[:, None] * out_features + n_off[None, :], acc,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_param = nn.Parameter(torch.empty(out_features)) if bias else None
        torch.nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = (1.0 / in_features) ** 0.5
        torch.nn.init.uniform_(self.bias_param, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        in_flat = x.numel() // batch
        out = torch.empty((batch, self.out_features), dtype=x.dtype, device=x.device)
        w = self.weight.t().contiguous()
        if self.bias is not None:
            b = self.bias_param
        else:
            b = torch.zeros(self.out_features, dtype=x.dtype, device=x.device)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 128
        num_m = (batch + BLOCK_M - 1) // BLOCK_M
        num_n = self.out_features // BLOCK_N
        grid = (num_m * num_n,)
        _flatten_linear_kernel[grid](
            x, w, b, out,
            in_flat, self.out_features, batch,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
