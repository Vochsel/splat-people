"""Speed experiments for the pinned 4DAnyone trainer. No change to pixel sampling."""

import torch


class BatchGeometry:
    """Share a differentiable covariance across the views of one optimizer step."""

    def __init__(self, model):
        self.model = model
        self.params = model.covariance(packed=True)

    def evaluate(self, time, camera_center, threshold, visibility=None, packed=False):
        from fdanyone.reconstruction.gaussian import evaluate_conditional

        if not packed:
            raise ValueError("Training renderer requires packed covariance")
        # Cull with the same detached test as the original. Only evaluate position
        # and opacity (and their backward graphs) for surviving temporal samples.
        with torch.no_grad():
            dt = time - self.model.time
            valid = torch.exp(-0.5 * dt.square() / self.params[2])
            indices = torch.where(valid[:, 0] > threshold)[0]
        return evaluate_conditional(
            self.model, self.params, time, camera_center, threshold, visibility, indices
        )


class ChannelsLast(torch.nn.Module):
    """Keep the frozen VGG features in NHWC storage between convolutions."""

    def __init__(self, original):
        super().__init__()
        from fdanyone.nerfstudio.perceptual import VGG19_CONV_CHANNELS

        self.layers = len(VGG19_CONV_CHANNELS)
        self.original = original.to(memory_format=torch.channels_last)

    def forward(self, image):
        from fdanyone.nerfstudio.perceptual import (
            VGG19_FEATURE_LAYERS,
            VGG19_POOL_AFTER,
        )
        from torch.nn import functional as F

        value = image.contiguous(memory_format=torch.channels_last)
        features = []
        for i in range(1, self.layers + 1):
            weight = getattr(self.original, f"conv{i}_weight")
            bias = getattr(self.original, f"conv{i}_bias")
            value = F.conv2d(value, weight, bias, padding=1).relu_()
            if i in VGG19_FEATURE_LAYERS:
                features.append(value)
            if i in VGG19_POOL_AFTER:
                value = F.avg_pool2d(value, 2, 2)
        return tuple(features)


def accelerate_objective(objective):
    net = objective.perceptual
    if net is not None and not isinstance(net.features, ChannelsLast):
        net.features = ChannelsLast(net.features)
    return objective


class PerceptualSubset(torch.nn.Module):
    """Use the first N members of the shuffled batch for VGG only."""

    def __init__(self, perceptual, count):
        super().__init__()
        if count <= 0:
            raise ValueError("Perceptual sample count must be positive")
        self.net = perceptual
        self.count = count

    def forward(self, image, target):
        return self.net(image[: self.count], target[: self.count])
