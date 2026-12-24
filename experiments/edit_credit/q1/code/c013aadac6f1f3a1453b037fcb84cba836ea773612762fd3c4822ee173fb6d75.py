import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr,
                           input_features, height, width,
                           BLOCK: tl.constexpr):
    # x shape: (batch, input_features, height, width)
    # batch = total // (input_features * height * width)
    total = x_ptr.numel()
    batch = total // (input_features * height * width)
    half = input_features // 2

    pid = tl.program_id(0)
    # each program handles a chunk of the flattened output
    out_total = batch * height * width * half

    # loop over tiles with fixed grid
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, out_total, nprog * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < out_total
        # decompose idx -> (b, h, w)
        w = idx % width
        hw = idx // width
        h = hw % height
        b = hw // height

        # input index for x: (b, f, h, w) where f in [0, half) and [half, input_features)
        base_in = b * input_features * height * width + h * width + w
        a = tl.load(x_ptr + base_in + 0, mask=mask, other=0.0)
        b_val = tl.load(x_ptr + base_in + half, mask=mask, other=0.0)
        # GLU(dim=1): out = x[..., :half] * sigmoid(x[..., half:])
        sig = tl.sigmoid(b_val)
        glu = a * sig
        # fmod(x, 2.0)
        fmod = tl.fmod(glu, 2.0)
        # bias shape: (height//2? no) bias_shape = (2*height//2, width, input_features//2) = (height, width, half)
        # bias index: (h, w, f) where f is the half-index
        # but our output half-index corresponds to f in [0, half)
        # bias index = h * width * half + w * half + f
        # f here is the position within half. Since output is (batch, height, width, half),
        # the last dim index is f.
        # Wait: idx decomposes to (b, h, w) and the last dim (half) is implicit?
        # No: out_total = batch * height * width * half, so idx covers all 4 dims.
        # Let me redo: idx -> (b, h, w, f)
        # f = idx % half
        # rest = idx // half
        # w = rest % width
        # hw2 = rest // width
        # h = hw2 % height
        # b = hw2 // height
        # Recompute properly:
        f = idx % half
        rest = idx // half
        w2 = rest % width
        hw2 = rest // width
        h2 = hw2 % height
        b2 = hw2 // height

        base_in2 = b2 * input_features * height * width + h2 * width + w2
        a2 = tl.load(x_ptr + base_in2 + f, mask=mask, other=0.0)
        b2_val = tl.load(x_ptr + base_in2 + half + f, mask=mask, other=0.0)
        sig2 = tl.sigmoid(b2_val)
        glu2 = a2 * sig2
        fmod2 = tl.fmod(glu2, 2.0)
        bias_idx = h2 * width * half + w2 * half + f
        bias_val = tl.load(bias_ptr + bias_idx, mask=mask, other=0.0)
        result = fmod2 + bias_val
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[2], x.shape[3], self.input_features // 2,
                          dtype=x.dtype, device=x.device)
        height = x.shape[2]
        width = x.shape[3]
        grid = (256,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out,
            self.input_features, height, width,
            BLOCK=1024,
        )
        return out
