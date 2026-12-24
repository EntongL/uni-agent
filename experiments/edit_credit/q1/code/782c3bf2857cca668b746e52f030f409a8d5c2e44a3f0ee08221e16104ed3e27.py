import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(inp, out,
                  H, W, H_out, W_out,
                  k, s, pad,
                  C: tl.constexpr,
                  K2: tl.constexpr):
    pid = tl.program_id(0)
    wo = pid % W_out
    ho = pid // W_out

    c_offs = tl.arange(0, C)
    kk = tl.arange(0, K2)
    kh = kk // k
    kw = kk % k
    k_mask = kk < k * k

    sh = ho * s + kh - pad
    sw = wo * s + kw - pad
    sh_ok = (sh >= 0) & (sh < H)
    sw_ok = (sw >= 0) & (sw < W)

    # val[c, kk] = inp[c, sh, sw] if in-bounds else 0
    ptr = inp + c_offs[:, None] * (H * W) + sh[None, :] * W + sw[None, :]
    val = tl.load(ptr, mask=(sh_ok & sw_ok)[None, :], other=0.0)   # [C, K2]

    # CUDA-order out: out[ho*W_out+wo, c*K2+kk] = val[c,kk]
    col = c_offs[:, None] * K2 + kk[None, :]
    out_row = ho * W_out + wo
    tl.store(out + out_row * (C * K2) + col, val, mask=k_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        B, C, H, W = input_tensor.shape
        k = self.kernel_size
        s = self.stride
        pad = self.padding
        H_out = (H + 2 * pad - k) // s + 1
        W_out = (W + 2 * pad - k) // s + 1
        K2 = k * k
        out = torch.empty((B, H_out * W_out, C * K2),
                          device=input_tensor.device, dtype=input_tensor.dtype)
        grid = (H_out * W_out,)
        _probe_kernel[grid](
            input_tensor, out,
            H, W, H_out, W_out,
            k, s, pad,
            C=C, K2=K2,
        )
        return out
