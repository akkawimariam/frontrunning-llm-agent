"""Training loss of the fine-tuned model (Section 4.3.2, Eq. 4).

    L = alpha * L_label + (1 - alpha) * L_role,   alpha = 0.35  (training.yaml: label_loss_alpha)

* L_label is computed on the tokens of the label value only. Each example is weighted by
  the inverse square root of its class frequency (benign x 0.6); see
  ``class_weights.compute_label_weights``.
* L_role is computed on all other target tokens (tx_roles tags, role hashes, JSON
  structure). Rarer roles weigh more: the per-token weights come from
  ``class_weights.compute_tx_role_weights`` and are placed in the ``weights`` tensor by
  ``data_collator.WeightedWindowDataCollator``.
* The explanation is masked out of the loss: the collator sets the labels of every token
  inside the explanation value to -100 (``data_collator.tokenize_mask_and_weight``), so it
  contributes to neither term.

The function below is the loss arithmetic of ``qlora_trainer.WeightedLossTrainer.compute_loss``,
moved here unchanged so that the trainer and this description share one implementation.
"""
import torch

from data_collator import tokenize_mask_and_weight  # noqa: F401  (explanation masking, documented above)


def weighted_label_role_loss(shift_logits, shift_labels, shift_weights, shift_label_mask,
                             label_class_weight_per_example, alpha):
    """Return (loss, label_loss, roles_loss, label_weight_sum, roles_weight_sum).

    All tensors are already shifted by one position (next-token prediction) and restricted to
    the scored suffix of each sequence (``logits_to_keep``):
      shift_logits  [batch, n, vocab]   shift_labels [batch, n]   shift_weights [batch, n]
      shift_label_mask [batch, n] (1 on label-value tokens)   label_class_weight_per_example [batch]
    """
    batch_size, n_positions = shift_labels.shape[0], shift_labels.shape[1]

    loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
    per_token_loss = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )
    per_token_weight = shift_weights.view(-1)
    per_token_label_mask = shift_label_mask.view(-1)
    valid_mask = (shift_labels.view(-1) != -100).float()

    # two independent weighted-mean terms
    is_label_token = per_token_label_mask * valid_mask
    is_roles_token = (1.0 - per_token_label_mask) * valid_mask

    label_weight_sum = is_label_token.sum().clamp(min=1e-8)
    roles_weight_sum = (per_token_weight * is_roles_token).sum().clamp(min=1e-8)

    # broadcast each example's scalar label-class-weight across its own sequence positions
    label_class_weight_expanded = label_class_weight_per_example.unsqueeze(1).expand(batch_size, n_positions)
    per_token_label_class_weight = label_class_weight_expanded.reshape(-1)

    weighted_label_loss_sum = (per_token_loss * per_token_label_class_weight * is_label_token).sum()
    label_weighted_denom = (per_token_label_class_weight * is_label_token).sum().clamp(min=1e-8)
    label_loss = weighted_label_loss_sum / label_weighted_denom if label_weight_sum > 0 else torch.tensor(0.0, device=per_token_loss.device)

    weighted_roles_loss_sum = (per_token_loss * per_token_weight * is_roles_token).sum()
    roles_loss = weighted_roles_loss_sum / roles_weight_sum if roles_weight_sum > 0 else torch.tensor(0.0, device=per_token_loss.device)

    loss = alpha * label_loss + (1 - alpha) * roles_loss
    return loss, label_loss, roles_loss, label_weight_sum, roles_weight_sum
