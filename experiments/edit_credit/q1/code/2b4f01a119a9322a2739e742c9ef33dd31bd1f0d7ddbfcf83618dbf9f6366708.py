import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool2d_sigmoid_kernel(
    X_ptr, OUT_ptr,
    C, H_in, W_in, H_out, W_out,
    PH: tl.constexpr,
    PW: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_m = tl.program_id(1)

    # Decompose pid_m into (pid_oh, pid_ow)
    pid_oh = pid_m // W_out
    pid_ow = pid_m % W_out

    pid_n = pid_nc // C
    pid_c = pid_nc % C

    h_start = pid_oh * PH
    w_start = pid_ow * PW

    base = X_ptr + pid_n * (C * H_in * W_in) + pid_c * (H_in * W_in)

    # Tile-based loading: load PH x PW block and reduce
    dh_offs = tl.arange(0, PH)
    dw_offs = tl.arange(0, PW)

    # Create 2D index grid
    # For each (dh, dw) in [0,PH) x [0,PW), load X[base + (h_start+dh)*W_in + (w_start+dw)]
    # We'll do this with a loop over dh since PH is small
    s = tl.zeros((PW,), dtype=tl.float32)
    for dh in tl.range(PH):
        row_ptrs = base + (h_start + dh) * W_in + w_start + dw_offs
        vals = tl.load(row_ptrs)  # shape (PW,)
        s += vals.to(tl.float32)

    # Sum over PW dimension
    total = tl.sum(s, axis=0)  # scalar
    avg = total / (PH * PW).to(tl.float32)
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
        H_out = self.out_features
        W_out = self.out_features

        x_contig = x.contiguous()
        out = torch.empty((N, C, H_out, W_out), dtype=x_contig.dtype, device=x_contig.device)

        PH = H_in // H_out
        PW = W_in // W_out

        NC = N * C
        MW = H_out * W_out
        grid = (NC, MW)

        _avgpool2d_sigmoid_kernel[grid](
            x_contig, out,
            C, H_in, W_in, H_out, W_out,
            PH=PH,
            PW=PW,
        )
        return out
