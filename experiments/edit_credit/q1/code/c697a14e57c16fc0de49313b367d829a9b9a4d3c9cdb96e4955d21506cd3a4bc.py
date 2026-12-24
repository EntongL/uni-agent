import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_clamp_axis1_kernel(X, Y, N, RED, K, BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr):
    # X: (N, RED, K) contiguous. Reduce over axis 1 -> Y: (N, K).
    # Each program handles one output row (N*K) and loops RED.
    pid = tl.program_id(0)
    k = tl.arange(0, BLOCK_K)
    for base in range(pid, N * K, tl.num_programs(0)):
        n = base // K
        kk = base % K
        acc = tl.zeros((BLOCK_K,), dtype=X.dtype.element_ty)
        for r0 in tl.range(0, RED, BLOCK_N):
            offs = (n * RED + r0 + k) * K + kk
            m = (r0 + k) < RED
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
        _mean_clamp_axis1_kernel[grid](x, out, N, R, K, BLOCK_N=BLOCK_R, BLOCK_K=BLOCK_K)
        return out
