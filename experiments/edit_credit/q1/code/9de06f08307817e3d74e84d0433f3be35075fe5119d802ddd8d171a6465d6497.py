import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_sigmoid_2x2_kernel(
    X_ptr, OUT_ptr,
    C, H_in, W_in, H_out, W_out,
):
    """Kernel for 2x2 adaptive avg pool2d + sigmoid. H_in=2*H_out, W_in=2*W_out."""
    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    pid_n = pid_nc // C
    pid_c = pid_nc % C

    h0 = 2 * pid_oh
    w0 = 2 * pid_ow

    base = X_ptr + pid_n * (C * H_in * W_in) + pid_c * (H_in * W_in)

    v00 = tl.load(base + h0 * W_in + w0).to(tl.float32)
    v01 = tl.load(base + h0 * W_in + (w0 + 1)).to(tl.float32)
    v10 = tl.load(base + (h0 + 1) * W_in + w0).to(tl.float32)
    v11 = tl.load(base + (h0 + 1) * W_in + (w0 + 1)).to(tl.float32)

    avg = (v00 + v01 + v10 + v11) * 0.25
    res = tl.sigmoid(avg)

    out_idx = pid_nc * (H_out * W_out) + pid_oh * W_out + pid_ow
    tl.store(OUT_ptr + out_idx, res.to(OUT_ptr.dtype.element_ty))


@triton.jit
def _adaptive_avgpool2d_sigmoid_uniform_kernel(
    X_ptr, OUT_ptr,
    C, H_in, W_in, H_out, W_out,
    POOL_H: tl.constexpr,
    POOL_W: tl.constexpr,
):
    """Kernel for uniform adaptive avg pool2d + sigmoid where H_in%H_out==0, W_in%W_out==0."""
    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    pid_n = pid_nc // C
    pid_c = pid_nc % C

    h_start = pid_oh * POOL_H
    w_start = pid_ow * POOL_W

    base = X_ptr + pid_n * (C * H_in * W_in) + pid_c * (H_in * W_in)

    s = tl.zeros((), dtype=tl.float32)
    for dh in tl.range(POOL_H):
        for dw in tl.range(POOL_W):
            val = tl.load(base + (h_start + dh) * W_in + (w_start + dw))
            s += val.to(tl.float32)

    avg = s / (POOL_H * POOL_W).to(tl.float32)
    res = tl.sigmoid(avg)

    out_idx = pid_nc * (H_out * W_out) + pid_oh * W_out + pid_ow
    tl.store(OUT_ptr + out_idx, res.to(OUT_ptr.dtype.element_ty))


@triton.jit
def _adaptive_avgpool2d_sigmoid_general_kernel(
    X_ptr, OUT_ptr,
    C, H_in, W_in, H_out, W_out,
    MAX_PH: tl.constexpr,
    MAX_PW: tl.constexpr,
):
    """General kernel for adaptive avg pool2d + sigmoid with non-uniform regions."""
    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    pid_n = pid_nc // C
    pid_c = pid_nc % C

    h_start = (pid_oh * H_in) // H_out
    h_end = ((pid_oh + 1) * H_in) // H_out
    w_start = (pid_ow * W_in) // W_out
    w_end = ((pid_ow + 1) * W_in) // W_out

    h_count = h_end - h_start
    w_count = w_end - w_start

    base = X_ptr + pid_n * (C * H_in * W_in) + pid_c * (H_in * W_in)

    s = tl.zeros((), dtype=tl.float32)
    cnt = tl.zeros((), dtype=tl.float32)
    for dh in tl.range(MAX_PH):
        dh_valid = dh < h_count
        for dw in tl.range(MAX_PW):
            dw_valid = dw < w_count
            valid = dh_valid & dw_valid
            ih = h_start + dh
            iw = w_start + dw
            val = tl.load(base + ih * W_in + iw, mask=valid, other=0.0)
            s += tl.where(valid, val.to(tl.float32), 0.0)
            cnt += tl.where(valid, 1.0, 0.0)

    avg = s / cnt
    res = tl.sigmoid(avg)

    out_idx = pid_nc * (H_out * W_out) + pid_oh * W_out + pid_ow
    tl.store(OUT_ptr + out_idx, res.to(OUT_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        N, C, H_in, W_in = x.shape
        if isinstance(self.out_features, int):
            H_out = self.out_features
            W_out = self.out_features
        else:
            H_out, W_out = self.out_features

        x_contig = x.contiguous()
        out = torch.empty((N, C, H_out, W_out), dtype=x_contig.dtype, device=x_contig.device)

        NC = N * C
        grid = (NC, H_out, W_out)

        if H_in % H_out == 0 and W_in % W_out == 0:
            pool_h = H_in // H_out
            pool_w = W_in // W_out
            if pool_h == 2 and pool_w == 2:
                _adaptive_avgpool2d_sigmoid_2x2_kernel[grid](
                    x_contig, out,
                    C, H_in, W_in, H_out, W_out,
                )
            else:
                _adaptive_avgpool2d_sigmoid_uniform_kernel[grid](
                    x_contig, out,
                    C, H_in, W_in, H_out, W_out,
                    POOL_H=pool_h,
                    POOL_W=pool_w,
                )
        else:
            # Non-uniform: compute max pool region size
            max_ph = 0
            for oh in range(H_out):
                hs = (oh * H_in) // H_out
                he = ((oh + 1) * H_in) // H_out
                max_ph = max(max_ph, he - hs)
            max_pw = 0
            for ow in range(W_out):
                ws = (ow * W_in) // W_out
                we = ((ow + 1) * W_in) // W_out
                max_pw = max(max_pw, we - ws)
            max_ph = max(triton.next_power_of_2(max_ph), 1)
            max_pw = max(triton.next_power_of_2(max_pw), 1)
            _adaptive_avgpool2d_sigmoid_general_kernel[grid](
                x_contig, out,
                C, H_in, W_in, H_out, W_out,
                MAX_PH=max_ph,
                MAX_PW=max_pw,
            )

        return out
