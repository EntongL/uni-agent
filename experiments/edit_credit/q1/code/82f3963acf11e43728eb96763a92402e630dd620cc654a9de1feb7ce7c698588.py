import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    KH, KW,
    DIL, PAD, STR,
    Hout, Wout,
    K,            # KH*KW
    C_K,          # C*KH*KW
    HWout,        # Hout*Wout
    total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # decompose linear output index i in [0, N * C_K * HWout)
    sp = offs % HWout            # spatial in output
    rem = offs // HWout
    ck = rem % C_K               # c * K + k
    n = rem // C_K               # batch

    c = ck // K
    k = ck % K
    kh = k // KW
    kw = k % KW

    oh = sp // Wout
    ow = sp % Wout

    in_h = oh * STR - PAD + kh * DIL
    in_w = ow * STR - PAD + kw * DIL

    valid = mask & (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)

    # clamp for safe load
    in_h_c = tl.maximum(tl.minimum(in_h, H - 1), 0)
    in_w_c = tl.maximum(tl.minimum(in_w, W - 1), 0)
    n_c = tl.maximum(n, 0)

    x_idx = ((n_c * C + c) * H + in_h_c) * W + in_w_c
    val = tl.load(x_ptr + x_idx, mask=valid)
    val = tl.maximum(val, 0.0)
    val = tl.where(valid, val, 0.0)

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        N, C, H, W = x.shape
        kh = self.kernel_size
        kw = self.kernel_size
        dil = self.dilation
        pad = self.padding
        str_ = self.stride
        Hout = (H + 2 * pad - dil * (kh - 1) - 1) // str_ + 1
        Wout = (W + 2 * pad - dil * (kw - 1) - 1) // str_ + 1
        K = kh * kw
        C_K = C * K
        HWout = Hout * Wout
        total = N * C_K * HWout

        out = torch.empty((N, C_K, HWout), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_unfold_kernel[grid](
            x, out,
            N, C, H, W,
            kh, kw,
            dil, pad, str_,
            Hout, Wout,
            K, C_K, HWout,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


if __name__ == "__main__":
    from reference import get_inputs, get_init_inputs, Model
    torch.manual_seed(0)
    ref = Model(*get_init_inputs())
    inp = get_inputs()
    r = ref(inp)
    m = ModelNew(*get_init_inputs())
    o = m(inp)
    print(r.shape, o.shape)
    print(torch.allclose(r, o), (r - o).abs().max().item())
