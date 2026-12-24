import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_clamp_axis1_kernel(X, Y, N, RED, K, BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):
    # X: (N, RED, K) contiguous. Reduce over axis 1 -> Y: (N, K).
    pid = tl.program_id(0)
    kk = tl.arange(0, BLOCK_K)
    for base in range(pid, N * K, tl.num_programs(0)):
        n = base // K
        k0 = base % K
        acc = tl.zeros((BLOCK_K,), dtype=X.dtype.element_ty)
        for r0 in range(0, RED, BLOCK_R):
            offs = (n * RED + r0 + kk) * K + k0
            m = (r0 + kk) < RED
            vals = tl.load(X + offs, mask=m, other=0.0)
            acc += vals
        res = acc / RED
        res = tl.minimum(tl.maximum(res, 0.0), 1.0)
        tl.store(Y + base, res, mask=kk < K)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        N, R, K = x.shape
        out = torch.empty((N, K), dtype=x.dtype, device=x.device)
        BLOCK_R = triton.next_power_of_2(max(1, R))
        BLOCK_K = triton.next_power_of_2(max(1, K))
        grid = (256,)
        _mean_clamp_axis1_kernel[grid](x, out, N, R, K, BLOCK_R=BLOCK_R, BLOCK_K=BLOCK_K)
        return out
