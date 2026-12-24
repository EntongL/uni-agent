import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_kernel(
    x_ptr, w_ptr, out_ptr,
    N, C_in, C_out,
    D_in, H_in, W_in,
    D_out, H_out, W_out,
    KD, KH, KW,
    SD, SH, SW,
    PD, PH, PW,
    DD, DH, DW,
    BLOCK_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    oc = tl.arange(0, BLOCK_OUT)
    oc_mask = oc < C_out

    total = N * D_out * H_out * W_out
    for s in range(pid, total, num_progs):
        w_idx = s % W_out
        h_idx = (s // W_out) % H_out
        d_idx = (s // (W_out * H_out)) % D_out
        n_idx = s // (W_out * H_out * D_out)

        acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)

        for kd in range(KD):
            for kh in range(KH):
                for kw in range(KW):
                    d_in = d_idx * SD - PD + kd * DD
                    h_in = h_idx * SH - PH + kh * DH
                    w_in = w_idx * SW - PW + kw * DW

                    d_valid = (d_in >= 0) & (d_in < D_in)
                    h_valid = (h_in >= 0) & (h_in < H_in)
                    w_valid = (w_in >= 0) & (w_in < W_in)
                    spatial_valid = d_valid & h_valid & w_valid

                    for c in range(C_in):
                        x_val = tl.load(
                            x_ptr + (n_idx * C_in + c) * D_in * H_in * W_in
                            + d_in * H_in * W_in + h_in * W_in + w_in,
                            mask=spatial_valid,
                            other=0.0,
                        ).to(tl.float32)
                        w_val = tl.load(
                            w_ptr + oc * C_in * KD * KH * KW
                            + c * KD * KH * KW + kd * KH * KW + kh * KW + kw,
                            mask=oc_mask,
                            other=0.0,
                        ).to(tl.float32)
                        # Emulate the NPU conv GEMM which computes in bf16:
                        # round both operands to bf16 (8-bit mantissa) before
                        # the multiply, then accumulate the product in fp32.
                        x_val = x_val.to(tl.bfloat16).to(tl.float32)
                        w_val = w_val.to(tl.bfloat16).to(tl.float32)
                        acc += x_val * w_val

        out_off = (n_idx * C_out + oc) * D_out * H_out * W_out \
            + d_idx * H_out * W_out + h_idx * W_out + w_idx
        tl.store(out_ptr + out_off, acc, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, conv_params, conv3d_params):
        super().__init__()
        self.module_dict = nn.ModuleDict(
            {"conv": nn.Conv2d(**conv_params), "conv3d": nn.Conv3d(**conv3d_params)}
        )

    def forward(self, x):
        N, C_in, D_in, H_in, W_in = x.shape
        conv3d = self.module_dict["conv3d"]
        C_out = conv3d.out_channels
        KD, KH, KW = conv3d.kernel_size
        SD, SH, SW = conv3d.stride
        PD, PH, PW = conv3d.padding
        DD, DH, DW = conv3d.dilation

        D_out = (D_in + 2 * PD - DD * (KD - 1) - 1) // SD + 1
        H_out = (H_in + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        W_out = (W_in + 2 * PW - DW * (KW - 1) - 1) // SW + 1

        out = torch.empty((N, C_out, D_out, H_out, W_out), device=x.device, dtype=torch.float32)

        w = conv3d.weight
        BLOCK_OUT = 64
        grid = (256,)
        _conv3d_kernel[grid](
            x, w, out,
            N, C_in, C_out,
            D_in, H_in, W_in,
            D_out, H_out, W_out,
            KD, KH, KW,
            SD, SH, SW,
            PD, PH, PW,
            DD, DH, DW,
            BLOCK_OUT=BLOCK_OUT,
        )
        return out
