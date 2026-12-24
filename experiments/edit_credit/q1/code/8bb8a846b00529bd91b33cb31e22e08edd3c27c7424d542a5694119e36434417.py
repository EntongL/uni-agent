import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    X, IND, OUT,
    # x: [B, C, S, T] (CHW contiguous); out: [B, C, PO, PO]; indices: [B, C, PO, T]
    B, C, S, T, M, N, PO,
):
    pid_m = tl.program_id(0)   # batch
    pid_n = tl.program_id(1)   # channel
    pid_po = tl.program_id(2)  # pooled element index over [PO, PO]

    pid_h = pid_po // PO
    pid_w = pid_po % PO
    one = tl.arange(0, 1)

    # Gather at the indices' per-feature slot and pool it (1x1 feature block).
    ih = pid_h + pid_m * S
    iw = pid_w + pid_n * T
    val = tl.load(IND + (iw * N + ih) * M + pid_m)
    xv = tl.load(X + pid_m * S * T + ih * T + val + one)
    res = tl.sum(xv)

    ob = OUT + (pid_m * PO + pid_h) * PO + pid_w
    tl.store(ob + one, res)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        PO = self.num_features
        out = torch.empty((B, C, PO, PO), device=x.device, dtype=x.dtype)
        _gather_pool_kernel[(B, C, PO * PO)](
            x, indices, out,
            B, C, H, W, B, C, PO,
        )
        return out
