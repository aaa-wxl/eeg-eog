import torch
import torch.nn.functional as F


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
    classification_weight=1.0,
    ordinal_weight=0.5,
    regression_weight=0.5,
):
    """Combine three-class, ordinal, and PERCLOS regression objectives."""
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
