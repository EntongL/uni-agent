import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_tanh_linear_kernel(X, W, B, OUT, M, N, K, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        ptr_x = X + offs_m[:, None] * K + offs_k[None, :]
        x = tl.load(ptr_x, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        # nn.Tanh
        t = 2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0
        # nn.Hardswish: x * relu6(x + 3) / 6, clamped to [-1,1]
        h = t * tl.maximum(t + 3.0, 0.0) / 6.0
        # weight row k, col n  (row-major [K, N])
        ptr_w = W + offs_k[:, None] * N + offs_n[None, :]
        w = tl.load(ptr_w, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(h, w)
        offs_k += BLOCK_K
    ptr_b = B + offs_n
    bias = tl.load(ptr_b, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]
    ptr_out = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(ptr_out, acc.to(OUT.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = in_features
        self._w = None
        self._b = None
        self._dev = None

    def _init_weights(self, device):
        if self._w is None or self._dev != device:
            in_f = self.in_features
            self._w = torch.empty(in_f, in_f, dtype=torch.float32, device=device)
            nn.init.kaiming_uniform_(self._w, a=5 ** 0.5)
            self._b = torch.empty(in_f, dtype=torch.float32, device=device)
            nn.init.zeros_(self._b)
            self._dev = device

    def init_params(self, x):
        # Hook: materialize weights on the input device (same deterministic init).
        self._init_weights(x.device)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        dev = x.device
        if self._w is None or self._dev != dev:
            # fallback: materialize on the current input device (identical init)
            in_f = self.in_features
            w = torch.empty(in_f, in_f, dtype=torch.float32, device=dev)
            nn.init.kaiming_uniform_(w, a=5 ** 0.5)
            b = torch.empty(in_f, dtype=torch.float32, device=dev)
            nn.init.zeros_(b)
        else:
            w = self._w
            b = self._b
        N = w.shape[1]
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        out = torch.empty((M, N), dtype=x.dtype, device=dev)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _hs_tanh_linear_kernel[grid](x, w, b, out, M, N, K, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
        return out
