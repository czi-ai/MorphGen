from typing import Optional, Tuple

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

    def __init__(
        self, temperature: Optional[float] = 0.07, moco: Optional[bool] = False
    ):
        """
        Args:
            temperature (float): A scaling factor for the cosine similarities.
            moco (bool): If True, compute the loss between current features and a queue of embeddings.
        """
        super(SupervisedContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.moco = moco

    def similarity_logs(
        self,
        features1: torch.Tensor,
        features2: torch.Tensor,
        labels1: torch.Tensor,
        labels2: torch.Tensor,
        remove_self: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the average intra-class and inter-class similarities between two sets of embeddings.

        Args:
            features1 (torch.Tensor): Normalized embeddings of shape [N, dim].
            features2 (torch.Tensor): Normalized embeddings of shape [M, dim].
            labels1 (torch.Tensor): Labels for features1, shape [N].
            labels2 (torch.Tensor): Labels for features2, shape [M].
            remove_self (bool): If True, remove self-similarity (diagonal) from the inter-class similarities.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The average intra-class and inter-class similarities.
        """
        # Recompute cosine similarities without temperature scaling.
        cos_sim = torch.matmul(
            features1, features2.T
        )  # since features are normalized, this is cosine similarity

        # Create a mask for positive pairs: same label.
        labels1 = labels1.contiguous().view(-1, 1)
        labels2 = labels2.contiguous().view(1, -1)
        positive_mask = torch.eq(labels1, labels2).float()

        if remove_self:
            identity = torch.eye(features1.size(0), device=features1.device)
            # Intra-class mask: use the positive mask (which already excludes self-similarity).
            intra_mask = positive_mask
            # Inter-class mask: exclude positives and self-comparisons.
            inter_mask = (1 - identity) - positive_mask
        else:
            intra_mask = positive_mask
            inter_mask = 1 - positive_mask

        avg_intra_sim = (cos_sim * intra_mask).sum() / (intra_mask.sum() + 1e-12)
        avg_inter_sim = (cos_sim * inter_mask).sum() / (inter_mask.sum() + 1e-12)

        return avg_intra_sim, avg_inter_sim

    def contrast_helper(
        self,
        features1: torch.Tensor,
        labels1: torch.Tensor,
        features2: torch.Tensor,
        labels2: torch.Tensor,
        remove_self: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Helper function to compute the supervised contrastive loss between two sets of embeddings.

        Args:
            features1 (torch.Tensor): Embeddings of shape [N, dim].
            labels1 (torch.Tensor): Labels for features1, shape [N].
            features2 (torch.Tensor): Embeddings of shape [M, dim].
            labels2 (torch.Tensor): Labels for features2, shape [M].
            remove_self (bool): If True, remove self-comparisons (useful when features1 and features2 are the same).

        Returns:
            torch.Tensor: The computed supervised contrastive loss (a scalar).
        """
        # Normalize the current feature embeddings.
        features1 = F.normalize(features1, p=2, dim=1)
        features2 = F.normalize(features2, p=2, dim=1)
        # Batch mode: compute SCL using the current batch only.
        batch_size = features1.shape[0]

        # Compute cosine similarity matrix for all pairs in the batch.
        # Shape: [batch_size, batch_size]
        logits = torch.matmul(features1, features2.T) / self.temperature

        # For numerical stability, subtract the maximum logit per sample.
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        # Exponentiate the logits and apply the self-comparison mask.
        exp_logits = torch.exp(logits)

        # Create a mask for positive pairs: same label.
        labels1 = labels1.contiguous().view(-1, 1)
        labels2 = labels2.contiguous().view(1, -1)
        positive_mask = torch.eq(labels1, labels2).float()

        if remove_self:
            # If comparing a batch against itself, remove self-similarity.
            identity = torch.eye(features1.size(0), device=features1.device)
            positive_mask = positive_mask - identity
            exp_logits = exp_logits * (1 - identity)

        # Compute log probabilities.
        sum_exp = exp_logits.sum(dim=1, keepdim=True) + 1e-12
        log_prob = logits - torch.log(sum_exp)

        # For each sample, average log-probabilities over positive pairs.
        positive_sum = positive_mask.sum(dim=1) + 1e-12
        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / positive_sum

        positives_sum = positive_mask.sum(dim=1)

        loss = -mean_log_prob_pos.mean()

        avg_intra_sim, avg_inter_sim = self.similarity_logs(
            features1, features2, labels1, labels2, remove_self
        )

        return loss, positives_sum, avg_intra_sim, avg_inter_sim

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        queue_feats: Optional[torch.Tensor] = None,
        queue_labels: Optional[torch.Tensor] = None,
        queue_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the supervised contrastive loss. Depending on self.moco, the loss is computed
        either within the current batch or between current features and a queue of embeddings.

        Args:
            features (torch.Tensor): Feature embeddings of shape [batch_size, embedding_dim].
                                    They should be unnormalized; normalization is applied here.
            labels (torch.Tensor): Ground truth labels of shape [batch_size]. Can be any type
                                that supports equality comparison.
            queue_feats (Optional[torch.Tensor]): Embeddings from a memory queue of shape [queue_size, embedding_dim].
                                                Required if self.moco is True.
            queue_labels (Optional[torch.Tensor]): Corresponding labels for the queue embeddings of shape [queue_size].
                                                Required if self.moco is True.
            queue_mask (Optional[torch.Tensor]): Boolean mask for the queue embeddings of shape [queue_size].

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: The computed loss, sum of positive pairs,
            average intra-class similarity, and average inter-class similarity.
        """

        if self.moco:
            # MoCo mode: compare current features against the queue.
            if queue_feats is None or queue_labels is None or queue_mask is None:
                raise ValueError(
                    "Queue features and labels must be provided when self.moco is True"
                )
            # Check if queue is empty by checking the mask
            if queue_mask.sum() == 0:
                return features.sum() * 0.0, 0.0, 0.0, 0.0
            # Mask queue features and labels.
            queue_feats = queue_feats[queue_mask]
            queue_labels = queue_labels[queue_mask]

            loss, positives_sum, avg_intra_sim, avg_inter_sim = self.contrast_helper(
                features, labels, queue_feats, queue_labels, remove_self=False
            )

        else:
            # Compute loss within the current batch (remove self-similarity).
            loss, positives_sum, avg_intra_sim, avg_inter_sim = self.contrast_helper(
                features, labels, features, labels, remove_self=True
            )

        return loss, positives_sum, avg_intra_sim, avg_inter_sim


if __name__ == "__main__":
    feats = torch.randn(256, 512)
    labels = torch.randint(0, 1139, (256,))

    queue = torch.randn(16384, 512)
    queue_labels = torch.randint(0, 1139, (16384,))

    loss_fn = SupervisedContrastiveLoss(temperature=0.07, moco=True)

    loss, _, _, _ = loss_fn(
        feats, labels, queue, queue_labels, torch.ones(16384).bool()
    )

    print(loss)
