import torch
import triton
import triton.language as tl


@triton.jit
def _linear_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * in_features + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * in_features + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, in_features, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_n)
        acc += bias[None, :]

    # softplus: log(1 + exp(x))
    result = tl.log(1.0 + tl.exp(acc))

    # output is transposed: out[n, m]
    out_ptrs = out_ptr + offs_n[:, None] * batch_size + offs_m[None, :]
    tl.store(out_ptrs, result.to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(ModelNew, self).__init__()
        self._initialized = False
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=torch.float32))
        else:
            self.register_buffer("bias", torch.empty(0, dtype=torch.float32))

    def _init_weights(self):
        torch.nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.has_bias:
            bound = 1.0 / self.in_features ** 0.5
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._initialized:
            self._init_weights()
            self._initialized = True

        x = x.contiguous()
        batch_size = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features

        out = torch.empty(out_features, batch_size, dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16

        grid = (batch_size // BLOCK_M, out_features // BLOCK_N)
        _linear_softplus_kernel[grid](
            x, self.weight, self.bias, out,
            batch_size, in_features, out_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            HAS_BIAS=self.has_bias,
        )
        return out
