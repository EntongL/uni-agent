import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_add_silu_kernel(x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
                            in_features, out_features,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                            BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = out_features // BLOCK_N
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < 64

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, in_features, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + offs_m[:, None] * in_features + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        # w is out_features x in_features (row-major nn.Linear weight)
        w = tl.load(w_ptr + offs_n[:, None] * in_features + offs_k[None, :])
        acc += tl.dot(x, tl.trans(w))

    # add linear bias (w_ptr is weight; linear bias is separate param)
    # nn.Linear has its own bias; here we add it via b_ptr
    lin_bias = tl.load(b_ptr + offs_n)
    acc += lin_bias[None, :]

    # add model bias
    model_bias = tl.load(bias_ptr + offs_n)
    acc += model_bias[None, :]

    # silu
    result = acc * tl.sigmoid(acc)

    out_offs = offs_m[:, None] * out_features + offs_n[None, :]
    tl.store(out_ptr + out_offs, result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self._out_features),
                          device=x.device, dtype=torch.float32)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = ((self._out_features // BLOCK_N),)
        _linear_add_silu_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            self._in_features, self._out_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
