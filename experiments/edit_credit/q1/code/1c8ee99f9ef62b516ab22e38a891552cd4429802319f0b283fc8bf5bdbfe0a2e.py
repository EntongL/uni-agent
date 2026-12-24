import torch
import torch.nn as nn
import torch.nn.init as init
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear(x_ptr, wT_ptr, b_ptr, out_ptr,
                     M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = wT_ptr + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=x_ptr.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        # fuse hardtanh(x) = clamp(x, 0, 1); applied twice in reference -> same
        a = tl.maximum(tl.minimum(a, 1.0), 0.0)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK
        w_ptrs += BK * N

    acc = acc + tl.load(b_ptr + offs_n)[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features=None, out_features=None):
        super().__init__()
        if in_features is None:
            in_features = 1024
        if out_features is None:
            out_features = 512
        self.in_features = in_features
        self.out_features = out_features
        # buffers (not Parameters) so nn.Module keeps no Parameter/Module attrs
        # that could shadow inherited to()/npu()/device()/__call__.
        # torch.nn.init self-initializes on every __init__ call (reference
        # nn.Linear semantics), so weight/bias are never left uninitialized.
        self.register_buffer("weight", torch.empty(out_features, in_features))
        self.register_buffer("bias", torch.empty(out_features))
        init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = 1.0 / (in_features ** 0.5) if in_features > 0 else 0.0
        init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        Wt = self.weight  # (N, K), contiguous
        B = self.bias     # (N,)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_linear[grid](x, Wt, B, out, M, N, K,
                               BM=BM, BN=BN, BK=BK)
        return out
