import torch

from pact_gbm.losses.auxiliary import auxiliary_loss


def transfer_loss(predictions: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                  weights: torch.Tensor, confidence: torch.Tensor, paired: torch.Tensor,
                  epoch: int, ramp_epochs: int, lambda_pair: float, lambda_unpaired: float) -> tuple:
    pair = auxiliary_loss(predictions[paired], target[paired], mask[paired], weights)
    unpaired = auxiliary_loss(predictions[~paired], target[~paired], mask[~paired], weights, confidence[~paired])
    ramp = min(1.0, (epoch+1)/max(1, ramp_epochs))
    return ramp*(lambda_pair*pair+lambda_unpaired*unpaired), pair, unpaired
