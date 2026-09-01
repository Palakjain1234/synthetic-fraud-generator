"""
Evaluation metrics for synthetic fraud data quality.

Metrics:
1. Statistical fidelity: distribution overlap, correlation structure
2. Type separation: cluster quality between subtypes
3. Downstream utility: classifier performance with synthetic data
4. Privacy: nearest-neighbor distance to real data
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, auc, roc_auc_score
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics.pairwise import euclidean_distances
import logging

logger = logging.getLogger(__name__)


def statistical_fidelity(
    real_data: np.ndarray,
    synthetic_data: np.ndarray,
    feature_names: Optional[list] = None
) -> Dict[str, float]:
    """
    Measure statistical fidelity between real and synthetic data.
    
    Args:
        real_data: Real data array
        synthetic_data: Synthetic data array
        feature_names: Feature names (optional)
    
    Returns:
        Dictionary of fidelity metrics
    """
    metrics = {}
    
    # Kolmogorov-Smirnov test for marginal distributions
    ks_scores = []
    for i in range(real_data.shape[1]):
        ks_stat, _ = ks_2samp(real_data[:, i], synthetic_data[:, i])
        ks_scores.append(ks_stat)
    
    metrics['ks_statistic_mean'] = np.mean(ks_scores)
    metrics['ks_statistic_max'] = np.max(ks_scores)
    
    # Wasserstein distance for distributions
    wasserstein_scores = []
    for i in range(real_data.shape[1]):
        wd = wasserstein_distance(real_data[:, i], synthetic_data[:, i])
        wasserstein_scores.append(wd)
    
    metrics['wasserstein_mean'] = np.mean(wasserstein_scores)
    
    # Correlation structure comparison
    real_corr = np.corrcoef(real_data.T)
    synthetic_corr = np.corrcoef(synthetic_data.T)
    corr_diff = np.abs(real_corr - synthetic_corr)
    
    metrics['correlation_mae'] = np.mean(corr_diff)
    metrics['correlation_max_error'] = np.max(corr_diff)
    
    logger.info(f"Statistical fidelity: KS={metrics['ks_statistic_mean']:.4f}, "
                f"Corr_MAE={metrics['correlation_mae']:.4f}")
    
    return metrics


def cluster_separation(
    data: np.ndarray,
    labels: np.ndarray
) -> Dict[str, float]:
    """
    Measure cluster separation quality for fraud subtypes.
    
    Args:
        data: Feature data
        labels: Subtype labels
    
    Returns:
        Dictionary of cluster quality metrics
    """
    metrics = {}
    
    # Silhouette score (higher is better, range [-1, 1])
    silhouette = silhouette_score(data, labels)
    metrics['silhouette_score'] = silhouette
    
    # Calinski-Harabasz index (higher is better)
    ch_score = calinski_harabasz_score(data, labels)
    metrics['calinski_harabasz'] = ch_score
    
    # Inter-cluster vs intra-cluster distance ratio
    unique_labels = np.unique(labels)
    intra_distances = []
    inter_distances = []
    
    for label in unique_labels:
        cluster_data = data[labels == label]
        
        # Intra-cluster distances
        if len(cluster_data) > 1:
            intra_dist = euclidean_distances(cluster_data).mean()
            intra_distances.append(intra_dist)
        
        # Inter-cluster distances
        other_data = data[labels != label]
        if len(other_data) > 0:
            inter_dist = euclidean_distances(cluster_data, other_data).mean()
            inter_distances.append(inter_dist)
    
    if intra_distances and inter_distances:
        metrics['inter_intra_ratio'] = np.mean(inter_distances) / np.mean(intra_distances)
    
    logger.info(f"Cluster separation: Silhouette={silhouette:.4f}, CH={ch_score:.2f}")
    
    return metrics


def downstream_utility(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_test_X: np.ndarray,
    real_test_y: np.ndarray,
    synthetic_X: Optional[np.ndarray] = None,
    synthetic_y: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Measure downstream utility by training classifiers.
    
    Compares:
    1. Baseline: trained on real data only
    2. Augmented: trained on real + synthetic data
    
    Args:
        real_train_X: Real training features
        real_train_y: Real training labels
        real_test_X: Real test features
        real_test_y: Real test labels
        synthetic_X: Synthetic features (optional)
        synthetic_y: Synthetic labels (optional)
    
    Returns:
        Dictionary of utility metrics
    """
    metrics = {}
    
    # Baseline: train on real data only
    clf_baseline = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_baseline.fit(real_train_X, real_train_y)
    
    baseline_pred = clf_baseline.predict(real_test_X)
    baseline_proba = clf_baseline.predict_proba(real_test_X)[:, 1]
    
    # Calculate baseline metrics
    precision, recall, _ = precision_recall_curve(real_test_y, baseline_proba)
    metrics['baseline_aupr'] = auc(recall, precision)
    metrics['baseline_auroc'] = roc_auc_score(real_test_y, baseline_proba)
    
    # Augmented: train on real + synthetic (if provided)
    if synthetic_X is not None and synthetic_y is not None:
        augmented_X = np.vstack([real_train_X, synthetic_X])
        augmented_y = np.concatenate([real_train_y, synthetic_y])
        
        clf_augmented = RandomForestClassifier(n_estimators=100, random_state=42)
        clf_augmented.fit(augmented_X, augmented_y)
        
        augmented_pred = clf_augmented.predict(real_test_X)
        augmented_proba = clf_augmented.predict_proba(real_test_X)[:, 1]
        
        precision_aug, recall_aug, _ = precision_recall_curve(real_test_y, augmented_proba)
        metrics['augmented_aupr'] = auc(recall_aug, precision_aug)
        metrics['augmented_auroc'] = roc_auc_score(real_test_y, augmented_proba)
        
        # Improvement metrics
        metrics['aupr_improvement'] = metrics['augmented_aupr'] - metrics['baseline_aupr']
        metrics['auroc_improvement'] = metrics['augmented_auroc'] - metrics['baseline_auroc']
        
        logger.info(f"Downstream utility: Baseline AUPR={metrics['baseline_aupr']:.4f}, "
                    f"Augmented AUPR={metrics['augmented_aupr']:.4f}")
    else:
        logger.info(f"Downstream utility: Baseline AUPR={metrics['baseline_aupr']:.4f}")
    
    return metrics


def privacy_check(
    synthetic_data: np.ndarray,
    real_data: np.ndarray,
    k: int = 5
) -> Dict[str, float]:
    """
    Check privacy preservation via nearest-neighbor distances.
    
    Measures how close synthetic records are to real records.
    Too close indicates potential memorization/privacy leak.
    
    Args:
        synthetic_data: Synthetic data
        real_data: Real data
        k: Number of nearest neighbors
    
    Returns:
        Dictionary of privacy metrics
    """
    metrics = {}
    
    # Compute distances from synthetic to real
    distances = euclidean_distances(synthetic_data, real_data)
    
    # Minimum distance to any real record
    min_distances = distances.min(axis=1)
    metrics['min_distance_mean'] = np.mean(min_distances)
    metrics['min_distance_std'] = np.std(min_distances)
    metrics['min_distance_min'] = np.min(min_distances)
    
    # Average distance to k nearest neighbors
    k_nearest = np.partition(distances, k, axis=1)[:, :k]
    k_nearest_mean = k_nearest.mean(axis=1)
    metrics['k_nearest_mean'] = np.mean(k_nearest_mean)
    metrics['k_nearest_std'] = np.std(k_nearest_mean)
    
    # Count records that are suspiciously close (potential memorization)
    threshold = np.percentile(min_distances, 5)
    n_suspicious = (min_distances < threshold).sum()
    metrics['n_suspicious'] = n_suspicious
    metrics['suspicious_ratio'] = n_suspicious / len(synthetic_data)
    
    logger.info(f"Privacy check: Min dist mean={metrics['min_distance_mean']:.4f}, "
                f"Suspicious={metrics['suspicious_ratio']:.2%}")
    
    return metrics


def compute_all_metrics(
    real_data: np.ndarray,
    synthetic_data: np.ndarray,
    real_labels: Optional[np.ndarray] = None,
    synthetic_labels: Optional[np.ndarray] = None,
    test_data: Optional[Tuple[np.ndarray, np.ndarray]] = None
) -> Dict[str, Dict[str, float]]:
    """
    Compute all evaluation metrics.
    
    Args:
        real_data: Real feature data
        synthetic_data: Synthetic feature data
        real_labels: Real subtype labels (optional)
        synthetic_labels: Synthetic subtype labels (optional)
        test_data: Tuple of (test_X, test_y) for downstream utility (optional)
    
    Returns:
        Dictionary containing all metric categories
    """
    all_metrics = {}
    
    # Statistical fidelity
    all_metrics['statistical_fidelity'] = statistical_fidelity(
        real_data, synthetic_data
    )
    
    # Cluster separation (if labels available)
    if synthetic_labels is not None:
        all_metrics['cluster_separation'] = cluster_separation(
            synthetic_data, synthetic_labels
        )
    
    # Privacy check
    all_metrics['privacy'] = privacy_check(synthetic_data, real_data)
    
    # Downstream utility (if test data available)
    if test_data is not None and real_labels is not None:
        test_X, test_y = test_data
        all_metrics['downstream_utility'] = downstream_utility(
            real_data, real_labels,
            test_X, test_y,
            synthetic_data, synthetic_labels
        )
    
    return all_metrics
