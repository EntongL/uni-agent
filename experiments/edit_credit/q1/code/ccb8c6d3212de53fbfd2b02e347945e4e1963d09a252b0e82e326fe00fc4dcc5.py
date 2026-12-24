import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(X, IDX, OUT,
                        B, C, H, W,
                        out_h, out_w,
                        TH, TW):
    pid = tl.program_id(0)
    c = pid % C
    b = (pid // C) % B
    oh = (pid // (C * B)) % out_h
    ow = (pid // (C * B * out_h)) % out_w

    base_in = (b * C + c) * H * W
    base_idx = (b * C + c) * H * W
    base_out = ((b * out_h + oh) * out_w + ow) * C + c

    s = tl.zeros((1,), dtype=tl.float32)
    for k in tl.static_range(TH):
        h = oh * TH + k
        for j in tl.static_range(TW):
            w = ow * TW + j
            idx = tl.load(IDX + base_idx + (h * W + w))
            v = tl.load(X + base_in + (h * W + idx))
            s += v

    avg = s / (TH * TW)
    tl.store(OUT + base_out, avg)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = tuple(pool_output_size)

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        B, C, H, W = x.shape
        out_h, out_w = self.pool_output_size

        TH = H // out_h
        TW = W // out_w

        out = torch.empty((B, C, out_h, out_w), dtype=x.dtype, device=x.device)

        grid = (B * C * out_h * out_w,)
        _gather_pool_kernel[grid](
            x, indices, out,
            B, C, H, W, out_h, out_w, TH, TW,
            num_warps=1,
        )
        return out
