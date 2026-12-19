import torch
import torch.nn.functional as functional


def distillation_loss(student: torch.Tensor, teacher: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    return temperature**2*functional.kl_div(functional.log_softmax(student.float()/temperature, dim=1),
                                           functional.softmax(teacher.detach().float()/temperature, dim=1), reduction="batchmean")
