from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskLoss(nn.Module):
    """
    Multi-task loss:
      - Action: CrossEntropy (supports class weight + label smoothing)
      - Point : CrossEntropy (supports class weight + label smoothing)
      - Server: BCEWithLogits (supports pos_weight)
    """
    def __init__(
        self,
        w_action: float = 1.0,
        w_point: float = 1.0,
        w_server: float = 0.5,
        label_smoothing: float = 0.0,
        server_pos_weight: float = 1.0,
        action_class_weight: Optional[torch.Tensor] = None,
        point_class_weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.w_action = w_action
        self.w_point = w_point
        self.w_server = w_server
        self.ls = label_smoothing
        self.server_pos_weight = server_pos_weight
        self.aw = action_class_weight
        self.pw = point_class_weight

    def forward(self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        logits_action = outputs["logits_action"]
        logits_point  = outputs["logits_point"]
        logits_server = outputs["logits_server"]

        y_action = targets["y_action"]
        y_point  = targets["y_point"]
        y_server = targets["y_server"].float()

        la = F.cross_entropy(logits_action, y_action, weight=self.aw, label_smoothing=self.ls)
        lp = F.cross_entropy(logits_point,  y_point,  weight=self.pw, label_smoothing=self.ls)

        pos_w = torch.tensor(self.server_pos_weight, device=logits_server.device, dtype=logits_server.dtype)
        ls = F.binary_cross_entropy_with_logits(logits_server, y_server, pos_weight=pos_w, reduction="mean")

        loss = self.w_action * la + self.w_point * lp + self.w_server * ls
        return {
            "loss": loss,
            "loss_action": la.detach(),
            "loss_point":  lp.detach(),
            "loss_server": ls.detach(),
        }
