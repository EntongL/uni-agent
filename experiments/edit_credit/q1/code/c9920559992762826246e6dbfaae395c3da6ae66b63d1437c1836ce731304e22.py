import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool_relu_v2(
    X_ptr, OUT_ptr,
    N, C, H_in, W_in, OH_in, OW_in,
):
    pid = tl.program_id(0)
    COW = C * OH_in * OW_in
    OWW = OH_in * OW_in
    n = pid // COW
    rem = pid % COW
    c = rem // OWW
    rem2 = rem % OWW
    oh = rem2 // OW_in
    ow = rem2 % OW_in

    hs = (oh * H_in) // OH_in
    he = ((oh + 1) * H_in) // OH_in
    ws = (ow * W_in) // OW_in
    we = ((ow + 1) * W_in) // OW_in

    cnt_h = he - hs
    cnt_w = we - ws
    cnt = cnt_h * cnt_w

    base = ((n * C + c) * H_in) * W_in

    ssum = tl.zeros((1,), dtype=X_ptr.dtype.element_ty)
    for dh in tl.range(0, cnt_h):
        row_off = (hs + dh) * W_in
        for dw in tl.range(0, cnt_w):
            v = tl.load(X_ptr + base + row_off + (ws + dw))
            ssum += v

    avg = ssum / cnt.to(X_ptr.dtype.element_ty)
    res = tl.maximum(avg, tl.zeros((1,), dtype=X_ptr.dtype.element_ty))

    obase = ((n * C + c) * OH_in) * OW_in + oh * OW_in + ow
    tl.store(OUT_ptr + obase, res)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh = int(output_size[0])
            self.ow = int(output_size[1])
        else:
            self.oh = int(output_size)
            self.ow = int(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H_in, W_in = x.shape
        OH_in = self.oh
        OW_in = self.ow

        out = torch.empty((N, C, OH_in, OW_in), dtype=x.dtype, device=x.device)

        total = N * C * OH_in * OW_in
        grid = (total,)
        _adaptive_avgpool_relu_v2[grid](
            x, out,
            N, C, H_in, W_in, OH_in, OW_in,
        )
        return out
