import torch
import torch.nn.functional as F


LOSS_MODE_WEIGHTS = {
    "classification": (1.0, 0.0, 0.0),
    "classification_ordinal": (1.0, 0.5, 0.0),
    "classification_regression": (1.0, 0.0, 0.5),
    "full": (1.0, 0.5, 0.5),
}


def resolve_loss_weights(loss_mode):
    if loss_mode not in LOSS_MODE_WEIGHTS:
        supported = ", ".join(sorted(LOSS_MODE_WEIGHTS))
        raise ValueError(f"unsupported loss_mode `{loss_mode}`. Supported: {supported}")
    return LOSS_MODE_WEIGHTS[loss_mode]


def apply_auxiliary_modality_dropout(batch, drop_probability=0.2, modalities=("eog",)):
    """Drop optional modalities while keeping EEG available."""
    if not 0.0 <= drop_probability <= 1.0:
        raise ValueError("drop_probability must be in [0, 1]")

    output = {
        key: value
        for key, value in batch.items()
        if key not in ("modalities", "modality_mask")
    }
    output["modalities"] = {name: value.clone() for name, value in batch["modalities"].items()}
    output["modality_mask"] = {
        name: value.clone() for name, value in batch["modality_mask"].items()
    }

    for name in modalities:
        if name == "eeg":
            continue
        if name not in output["modalities"] or name not in output["modality_mask"]:
            continue

        mask = output["modality_mask"][name]
        random_keep = (torch.rand_like(mask.float()) >= drop_probability).float()
        new_mask = mask.float() * random_keep
        output["modality_mask"][name] = new_mask

        view_shape = [new_mask.shape[0]] + [1] * (output["modalities"][name].ndim - 1)
        output["modalities"][name] = output["modalities"][name] * new_mask.reshape(view_shape)

    return output


def multitask_loss(
    outputs,
    targets,
    classification_weight=None,
    ordinal_weight=None,
    regression_weight=None,
    loss_mode="full",
):
    """Combine three-class, ordinal, and PERCLOS regression objectives."""
    default_classification, default_ordinal, default_regression = resolve_loss_weights(loss_mode)
    if classification_weight is None:
        classification_weight = default_classification
    if ordinal_weight is None:
        ordinal_weight = default_ordinal
    if regression_weight is None:
        regression_weight = default_regression

    class_target = targets["class"].long()
    ordinal_target = targets["ordinal"].float()
    perclos_target = targets["perclos"].float()
    if perclos_target.ndim > 1:
        perclos_target = perclos_target[:, -1]

    classification = F.cross_entropy(outputs["class_logits"], class_target)
    ordinal = F.binary_cross_entropy_with_logits(outputs["ordinal_logits"], ordinal_target)
    regression = F.smooth_l1_loss(outputs["perclos"].squeeze(-1), perclos_target)

    total = (
        classification_weight * classification
        + ordinal_weight * ordinal
        + regression_weight * regression
    )
    components = {
        "classification": classification.detach(),
        "ordinal": ordinal.detach(),
        "regression": regression.detach(),
    }
    return total, components
