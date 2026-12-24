import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_kernel(x_ptr, idx_ptr, out_ptr,
                   C, H, W, NF,
                   BLOCK_W: tl.constexpr):
    # torch.gather(x, 2, indices) with x:(N,C,H,W), idx:(N,C,NF,W)
    # out[n,c,i,w] = x[n,c, idx[n,c,i,w], w]
    n = tl.program_id(0)
    c = tl.program_id(1)
    i = tl.program_id(2)
    offs_w = tl.arange(0, BLOCK_W)
    mask_w = offs_w < W
    base_in = ((n * C + c) * H + i) * W
    base_idx = ((n * C + c) * NF + i) * W
    base_out = ((n * C + c) * NF + i) * W
    idx = tl.load(idx_ptr + base_idx + offs_w, mask=mask_w, other=0)
    vals = tl.load(x_ptr + base_in + idx, mask=mask_w, other=0.0)
    tl.store(out_ptr + base_out + offs_w, vals, mask=mask_w)


@triton.jit
def _adaptive_pool_kernel(g_ptr, out_ptr,
                          C, Hp, W, Ho, Wo,
                          BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # g:(N,C,Hp,W) -> out:(N,C,Ho,Wo) via AdaptiveAvgPool2d((Ho,Wo))
    n = tl.program_id(0)
    c = tl.program_id(1)
    p = tl.program_id(2)
    ph = p // Wo
    pw = p % Wo
    h_start = ph * Hp // Ho
    h_end = (ph + 1) * Hp // Ho
    w_start = pw * W // Wo
    w_end = (pw + 1) * W // Wo
    hcnt = h_end - h_start
    wcnt = w_end - w_start
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    base = (n * C + c) * Hp * W + h_start * W + w_start
    acc = tl.load(g_ptr + base + offs_h[:, None] * W + offs_w[None, :],
                  mask=(offs_h[:, None] < hcnt) & (offs_w[None, :] < wcnt),
                  other=0.0)
    avg = tl.sum(acc) / (hcnt * wcnt)
    out_off = (n * C + c) * Ho * Wo + ph * Wo + pw
    tl.store(out_ptr + out_off, avg)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        x = x.contiguous()
        N, C, H, W = x.shape
        NF = indices.shape[2]
        Ho, Wo = self.pool_output_size
        dev = x.device

        gathered = torch.empty((N, C, NF, W), device=dev, dtype=x.dtype)
        BW = max(triton.next_power_of_2(W), 1)
        _gather_kernel[(N, C, NF)](x, indices, gathered, C, H, W, NF, BLOCK_W=BW)

        out = torch.empty((N, C, Ho, Wo), device=dev, dtype=x.dtype)
        BHP = max(triton.next_power_of_2(NF), 1)
        BWP = max(triton.next_power_of_2(W), 1)
        _adaptive_pool_kernel[(N, C, Ho * Wo)](gathered, out, C, NF, W, Ho, Wo,
                                               BLOCK_H=BHP, BLOCK_W=BWP)
        return out
