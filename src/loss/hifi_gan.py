"""HiFi Gan Losses"""


def feature_loss(real_features, generated_features):
    """
    Loss = L-1 norm between features according to the article
    """
    return 2 * sum(
        (real - generated).abs().mean()
        for real_branch, generated_branch in zip(
            real_features, generated_features, strict=True
        )
        for real, generated in zip(real_branch, generated_branch, strict=True)
    )


def discriminator_loss(real_scores, generated_scores):
    losses = [
        ((1 - real).square().mean(), generated.square().mean())
        for real, generated in zip(real_scores, generated_scores, strict=True)
    ]
    return (
        sum(real + generated for real, generated in losses),
        [real.detach() for real, _ in losses],  # for logging
        [generated.detach() for _, generated in losses],  # for logging
    )


def generator_loss(generated_scores):
    losses = [(1 - generated).square().mean() for generated in generated_scores]
    return sum(losses), losses
