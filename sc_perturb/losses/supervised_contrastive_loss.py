import torch
import torch.nn as nn
import torch.nn.functional as F

class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Loss as described in
    "Supervised Contrastive Learning" (Khosla et al., 2020).

    For a mini-batch with N examples, the loss for an anchor sample i is given by

        ℓ_i = -1/|P(i)| ∑_{p∈P(i)} log [ exp(sim(z_i, z_p)/τ) / ∑_{a=1}^{N, a≠i} exp(sim(z_i, z_a)/τ) ]

    where:
        - P(i) is the set of indices of samples (excluding i) in the batch that have the same label as i.
        - sim(u, v) is the cosine similarity between u and v.
        - τ is a temperature parameter.

    If no other sample with the same label exists in the batch for a given anchor,
    its contribution is effectively ignored.
    """

    def __init__(self, temperature: float = 0.07):
        """
        Args:
            temperature (float): A scaling factor for the cosine similarities.
        """
        super(SupervisedContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features (torch.Tensor): Feature embeddings of shape [batch_size, embedding_dim].
                                     It is recommended to be unnormalized; normalization is applied inside.
            labels (torch.Tensor): Ground truth labels of shape [batch_size]. Can be of any type
                                   that supports equality comparison.
        Returns:
            torch.Tensor: The computed supervised contrastive loss (a scalar).
        """
        # Normalize feature embeddings to unit vectors.
        features = F.normalize(features, p=2, dim=1)
        batch_size = features.shape[0]

        # Compute cosine similarity matrix between all pairs.
        logits = torch.div(torch.matmul(features, features.T), self.temperature)

        # For numerical stability, subtract the maximum logit for each sample.
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        # Create a mask that excludes self-comparisons.
        mask = torch.ones_like(logits) - torch.eye(batch_size, device=features.device)

        # Exponentiate logits and apply the mask.
        exp_logits = torch.exp(logits) * mask

        # Create a mask for positive pairs: samples with the same label.
        labels = labels.contiguous().view(-1, 1)
        positive_mask = torch.eq(labels, labels.T).float() - torch.eye(batch_size, device=features.device)

        # Compute log probabilities.
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        # For each sample, compute the mean log-likelihood over positive pairs.
        # Add a small constant in the denominator for numerical stability.
        positive_sum = positive_mask.sum(dim=1)
        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / (positive_sum + 1e-12)

        # The loss is the mean of the negative log-likelihoods.
        loss = -mean_log_prob_pos
        loss = loss.mean()

        return loss
