import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    X, IND, OUT,
    # x: [B, C, H, W] (CHW contiguous); out: [B, C, Ho, Wo]; indices: [B, C, PO, W]
    B, C, S, T, PO, Ho, Wo,
):
    pid_m = tl.program_id(0)   # batch
    pid_n = tl.program_id(1)   # channel
    pid_hw = tl.program_id(2)  # pooled (ho, wo)

    pid_h = pid_hw // Wo
    pid_w = pid_hw % Wo
    one = tl.arange(0, 1)

    # AdaptiveAvgPool2d exact input/output index mapping (PyTorch semantics).
    h0 = (pid_h * Ho) // PO
    h1 = ((pid_h + 1) * Ho) // PO
    w0 = (pid_w * Wo) // PO
    w1 = ((pid_w + 1) * Wo) // PO

    acc = tl.zeros((1, 1), tl.float32)
    for i in range(h0, h1):
        ih = i + pid_m * S
        for j in range(w0, w1):
            iw = j + pid_n * T
            val = tl.load(IND + (iw * C + ih) * B + pid_m)
            xv = tl.load(X + pid_m * S * T + ih * T + val + one)
            acc += xv
    cnt = (h1 - h0) * (w1 - w0)
    res = tl.sum(acc) / cnt

    ob = OUT + (pid_m * Ho + pid_h) * Wo + pid_w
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
        Ho, Wo = self.pool_output_size
        out = torch.empty((B, C, Ho, Wo), device=x.device, dtype=x.dtype)
        _gather_pool_kernel[(B, C, Ho * Wo)](
            x, indices, out,
            B, C, H, W, PO, Ho, Wo,
        )
        return out
