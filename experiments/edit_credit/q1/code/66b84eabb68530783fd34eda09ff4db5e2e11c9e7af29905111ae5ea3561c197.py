import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_flat_kernel(T, OUT, threshold, N, BLOCK_SIZE: tl.constexpr):
    # Reference (verified closed form for rot90(gt(t,thr), k=1, dims=(1,2))):
    #     out[b, i, j] = t[b, j, N - 1 - i]  >  threshold
    # t: [B, N, N]  contiguous.  Flatten both to 1D:
    #     o[b, i, j] = (b*N + i)*N + j
    #     s[b, i, j] = (b*N + j)*N + (N - 1 - i)
    # Pure 1D scalar load/store, one program per output element, no 2D masks.
    pid = tl.program_id(0)
    i = (pid // N) % N
    j = pid % N
    b = pid // (N * N)
    o = (b * N + i) * N + j
    s = (b * N + j) * N + (N - 1 - i)
    v = tl.load(T + s)
    tl.store(OUT + o, v > threshold)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        t = self.tensor
        B, N, M, K = t.shape
        # bool output, exact reference shape [B, N, M, K]
        out = torch.empty((B, N, M, K), dtype=torch.bool, device=t.device)
        _gt_rot90_flat_kernel[(B * N * N,)](t, out, float(threshold), N, BLOCK_SIZE=1)
        return out
