import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_kernel(X, OUT, S,
                      C, SP,
                      NUM_C, BLK_S):
    # X: (B, C, SP) contiguous, SP = H*W
    # OUT: (B, 1, SP) contiguous
    # Each program: one batch row b, a spatial tile of BLK_S, NUM_C contiguous features.
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_c = tl.program_id(2)

    offs_s = pid_s * BLK_S + tl.arange(0, BLK_S)
    c0 = pid_c * NUM_C

    acc = tl.zeros((BLK_S,), dtype=tl.float32)
    base = X + pid_b * (C * SP) + (c0 * SP) + offs_s
    for i in range(0, NUM_C):
        acc += tl.load(base + i * SP)

    acc = acc / (NUM_C.to(tl.float32))
    s = tl.load(S)
    acc = acc * s

    optr = OUT + pid_b * SP + offs_s
    tl.store(optr, acc.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.scalar_tensor = torch.scalar_tensor(1.0)
        self.num_features = num_features

    def forward(self, x):
        B, C, H, W = x.shape
        SP = H * W
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BLK_S = 1024
        grid_s = (SP + BLK_S - 1) // BLK_S

        NUM_C = C
        _mean_dim1_kernel[(B, grid_s, 1)](
            x, out, self.scalar_tensor, C, SP, NUM_C, BLK_S
        )
        return out
