import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(x_ptr, out_ptr,
                        H, W, C, Kh, Kw, d, ph, pw, sh, sw, NH, NW, P,
                        NBLK: tl.constexpr, PBLK: tl.constexpr):
    # Canonical row-major unfold layout (exactly F.unfold(F.relu(x))):
    #   out[n, c*K*K + kh*Kw + kw, i*NW + j] = relu(x[n, c, i*sh+kh*d-ph, j*sw+kw*d-pw])
    # One program per (c, i, j); 2-D window over the (nh, pw) receptive-field offsets.
    pid = tl.program_id(0)
    n = (pid // (NH * NW)) % C
    r = pid % (NH * NW)
    i = r // NW
    j = r % NW

    nh = tl.arange(0, NBLK)
    pw_ = tl.arange(0, PBLK)

    in_h = i * sh + nh * d - ph          # [NBLK]
    in_w = j * sw + pw_ * d - pw         # [PBLK]
    in_h2 = in_h[:, None]                # [NBLK,1]
    in_w2 = in_w[None, :]                # [1,PBLK]

    in_base = n * (H * W) + in_h2 * W + in_w2   # [NBLK,PBLK]
    in_mask = ((nh < N)[:, None]) & ((pw_ < P)[None, :]) & \
              (in_h2 >= 0) & (in_h2 < H) & (in_w2 >= 0) & (in_w2 < W)

    v = tl.load(x_ptr + in_base, mask=in_mask, other=0.0)   # [NBLK,PBLK]
    v = tl.maximum(v, 0.0)                                  # ReLU

    win_pos = nh * Kw + pw_                                  # [NBLK,PBLK]
    out_base = (n * Kh * Kw + win_pos) * P + i * NW + j       # [NBLK,PBLK]
    tl.store(out_ptr + out_base, v, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        d = self.dilation
        ph = pw = self.padding
        sh = sw = self.stride
        NH = (H + 2 * ph - d * (K - 1) - 1) // sh + 1
        NW = (W + 2 * pw - d * (K - 1) - 1) // sw + 1
        P = NH * NW

        out = torch.empty((B, C * K * K, P), dtype=x.dtype, device=x.device)
        NBLK = triton.next_power_of_2(K)
        PBLK = triton.next_power_of_2(P)
        _relu_unfold_kernel[(C * NH * NW,)](
            x, out, H, W, C, K, K, d, ph, pw, sh, sw, NH, NW, P,
            NBLK=NBLK, PBLK=PBLK,
        )
        return out
