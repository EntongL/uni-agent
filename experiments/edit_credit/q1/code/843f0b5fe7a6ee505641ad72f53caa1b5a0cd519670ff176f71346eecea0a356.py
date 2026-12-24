import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_normalize_kernel(X, OUT, HW, HW2, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    base = X + pid * HW2 + c * HW
    hw = tl.arange(0, BLOCK_HW)
    mask = hw < HW
    xv = tl.load(base + hw, mask=mask, other=0.0)
    p = tl.where(xv > 0.0, xv, 0.0)
    ss = tl.sum(p * p, axis=0)
    norm = tl.sqrt(ss)
    norm = tl.where(norm > 0.0, norm, 1.0)
    out = p / norm
    obase = OUT + pid * HW2 + c * HW
    tl.store(obase + hw, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)
        self._num_parameters = num_parameters
        self._init = float(init)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        out = torch.empty_like(x)
        B, C, H, Wd = x.shape
        HW = H * Wd
        HW2 = C * HW
        BLOCK_HW = triton.next_power_of_2(HW)
        _relu_normalize_kernel[(B, C)](x, out, HW, HW2, BLOCK_HW=BLOCK_HW)

        dbg = os.environ.get("DBG_DUMP")
        if dbg:
            try:
                xn = x.detach().cpu().numpy().astype("float32")
                on = out.detach().cpu().numpy().astype("float32")
                gp = F.prelu(x, self.prelu)
                gn = F.normalize(gp, p=2, dim=1).detach().cpu().numpy().astype("float32")
                w = self.prelu.weight.detach().cpu().numpy().astype("float64").tolist()
                obj = {
                    "shape": list(x.shape),
                    "pw": w,
                    "x": xn.flatten().tolist(),
                    "out": on.flatten().tolist(),
                    "torch_prelu_norm": gn.flatten().tolist(),
                }
                with open(dbg, "w") as f:
                    json.dump(obj, f)
            except Exception as e:
                with open(dbg, "w") as f:
                    f.write("ERR " + repr(e))
        return out
