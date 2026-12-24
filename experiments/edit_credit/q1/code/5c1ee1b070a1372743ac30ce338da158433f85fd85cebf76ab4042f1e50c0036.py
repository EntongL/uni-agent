import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, out_ptr,
    N: tl.constexpr,
    H, W, K, OC: tl.constexpr,
    C: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    # one program per (oh, ow); loop over batch n and out channels
    oh = tl.program_id(0)
    ow = tl.program_id(1)
    c = tl.arange(0, C)
    for nn in tl.arange(0, N):
        n = nn
        for koi in tl.arange(0, OC // BLOCK_OC):
            ko_off = koi * BLOCK_OC + tl.arange(0, BLOCK_OC)
            ko_mask = ko_off < OC
            acc = tl.zeros((BLOCK_OC,), dtype=tl.float32)
            for kh in range(0, K):
                for kw in range(0, K):
                    ih = oh + kh
                    iw = ow + kw
                    x_val = tl.load(
                        x_ptr + n * (C * H * W)
                        + c * (H * W)
                        + ih * W
                        + iw,
                    )  # shape (C,)
                    w_val = tl.load(
                        w_ptr + ko_off[:, None] * (C * K * K)
                        + c[None, :] * (K * K)
                        + kh * K
                        + kw,
                        mask=ko_mask[:, None],
                        other=0.0,
                    )  # shape (BLOCK_OC, C)
                    acc += tl.sum(w_val * x_val[None, :], axis=1)
            tl.store(
                out_ptr + n * (OC * H * W)
                + ko_off * (H * W)
                + oh * W
                + ow,
                acc,
                mask=ko_mask,
            )


@triton.jit
def _relu_kernel(x_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    val = tl.load(x_ptr + off, mask=mask, other=0.0)
    val = tl.maximum(val, 0.0)
    tl.store(x_ptr + off, val, mask=mask)


@triton.jit
def _relu_clamp_kernel(x_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    val = tl.load(x_ptr + off, mask=mask, other=0.0)
    val = tl.maximum(val, 0.0)
    val = tl.minimum(val, 0.5)
    tl.store(x_ptr + off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.layer_config = layer_config
        # Mirror the reference nn.Sequential structure exactly (same parameter
        # names: seq.0, seq.2, seq.4, seq.6 are Conv2d) so a state_dict copy
        # from the reference aligns, and RNG consumption order matches.
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding))
        layers.append(nn.ReLU())
        for i in range(layer_config[0]):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding))
            layers.append(nn.ReLU())
        self.seq = nn.Sequential(*layers)

    def _conv(self, x, weight, out_h, out_w):
        N, C, H, W = x.shape
        K = self.kernel_size
        OC = weight.shape[0]
        out = torch.empty((N, OC, out_h, out_w), device=x.device, dtype=torch.float32)
        BLOCK_OC = 16
        grid = (out_h, out_w)
        _conv2d_kernel[grid](
            x, weight, out,
            N, H, W, K, OC,
            C=C,
            BLOCK_OC=BLOCK_OC,
        )
        return out

    def forward(self, x):
        x = x.contiguous()
        K = self.kernel_size
        pad = self.padding
        # conv layers are at even indices of self.seq
        conv_weights = [self.seq[i].weight for i in range(0, len(self.seq), 2)]
        out_h = (x.shape[2] + 2 * pad - K) // self.stride + 1
        out_w = (x.shape[3] + 2 * pad - K) // self.stride + 1
        xp = torch.nn.functional.pad(x, (pad, pad, pad, pad))
        x = self._conv(xp, conv_weights[0], out_h, out_w)
        total = x.numel()
        BLOCK = 1024
        grid = ((total + BLOCK - 1) // BLOCK,)
        _relu_kernel[grid](x, total, BLOCK=BLOCK)
        h, w = out_h, out_w
        for i in range(1, len(conv_weights)):
            xp = torch.nn.functional.pad(x, (pad, pad, pad, pad))
            x = self._conv(xp, conv_weights[i], h, w)
            _relu_kernel[grid](x, total, BLOCK=BLOCK)
        _relu_clamp_kernel[grid](x, total, BLOCK=BLOCK)
        return x
