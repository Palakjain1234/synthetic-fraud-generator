"""
Quality control filters for synthetic fraud records.

Three-stage pipeline:
1. Realism filter: baseline classifier trained on real data
2. Novelty filter: nearest-neighbor distance check
3. Taxonomy filter: feature-subtype consistency check
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import euclidean_distances
import logging

logger = logging.getLogger(__name__)


class RealismFilter:
    """
    Realism filter using baseline classifier.
    
    Checks if synthetic records are realistic enough to be
    classified as the intended fraud subtype by a model
    trained on real data.
    """
    
    def __init__(
        self,
        threshold: float = 0.5,
        model_type: str = 'random_forest'
    ):
        """
        Initialize realism filter.
        
        Args:
            threshold: Minimum confidence threshold for acceptance
            model_type: Type of classifier ('random_forest', 'neural_net')
        """
        self.threshold = threshold
        self.model_type = model_type
        self.classifier = None
        
        if model_type == 'random_forest':
            self.classifier = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        logger.info(f"Initialized Realism Filter (threshold={threshold})")
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train realism classifier on real data.
        
        Args:
            X: Real feature data
            y: Real labels (fraud subtypes)
        """
        logger.info(f"Training realism classifier on {len(X)} real samples")
        self.classifier.fit(X, y)
    
    def filter(
        self,
        synthetic_data: np.ndarray,
        target_subtype: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Filter synthetic data based on realism.
        
        Args:
            synthetic_data: Synthetic feature data
            target_subtype: Expected fraud subtype
        
        Returns:
            Tuple of (passed_data, failed_data, confidence_scores)
        """
        if self.classifier is None:
            raise ValueError("Filter not trained. Call fit() first.")
        
        # Predict probabilities
        proba = self.classifier.predict_proba(synthetic_data)
        target_confidence = proba[:, target_subtype]
        
        # Apply threshold
        passed_mask = target_confidence >= self.threshold
        passed_data = synthetic_data[passed_mask]
        failed_data = synthetic_data[~passed_mask]
        
        pass_rate = len(passed_data) / len(synthetic_data) * 100
        logger.info(
            f"Realism filter: {len(passed_data)}/{len(synthetic_data)} passed "
            f"({pass_rate:.1f}%)"
        )
        
        return passed_data, failed_data, target_confidence


class NoveltyFilter:
    """
    Novelty filter using nearest-neighbor distance.
    
    Ensures synthetic records are:
    1. Not too close to real data (memorization check)
    2. Not too far from real data (on-manifold check)
    """
    
    def __init__(
        self,
        min_distance: float = 0.05,
        max_distance: float = 0.95,
        k_neighbors: int = 5
    ):
        """
        Initialize novelty filter.
        
        Args:
            min_distance: Minimum allowed distance to nearest real samples
            max_distance: Maximum allowed distance to nearest real samples
            k_neighbors: Number of nearest neighbors to consider
        """
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.k_neighbors = k_neighbors
        self.real_data = None
        
        logger.info(
            f"Initialized Novelty Filter "
            f"(min={min_distance}, max={max_distance})"
        )
    
    def fit(self, real_data: np.ndarray):
        """
        Store real data for distance computation.
        
        Args:
            real_data: Real feature data
        """
        self.real_data = real_data
        logger.info(f"Novelty filter fitted on {len(real_data)} real samples")
    
    def filter(
        self,
        synthetic_data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Filter synthetic data based on novelty.
        
        Args:
            synthetic_data: Synthetic feature data
        
        Returns:
            Tuple of (passed_data, failed_data, novelty_scores)
        """
        if self.real_data is None:
            raise ValueError("Filter not fitted. Call fit() first.")
        
        # Compute distances to k nearest real samples
        distances = euclidean_distances(synthetic_data, self.real_data)
        k_smallest = np.partition(distances, self.k_neighbors, axis=1)[:, :self.k_neighbors]
        novelty_scores = k_smallest.mean(axis=1)
        
        # Apply thresholds
        passed_mask = (novelty_scores >= self.min_distance) & (novelty_scores <= self.max_distance)
        passed_data = synthetic_data[passed_mask]
        failed_data = synthetic_data[~passed_mask]
        
        pass_rate = len(passed_data) / len(synthetic_data) * 100
        too_close = (novelty_scores < self.min_distance).sum()
        too_far = (novelty_scores > self.max_distance).sum()
        
        logger.info(
            f"Novelty filter: {len(passed_data)}/{len(synthetic_data)} passed "
            f"({pass_rate:.1f}%), {too_close} too close, {too_far} too far"
        )
        
        return passed_data, failed_data, novelty_scores


class TaxonomyFilter:
    """
    Taxonomy consistency filter.
    
    Checks if generated records' features are consistent with
    the defining characteristics of their intended fraud subtype.
    """
    
    def __init__(
        self,
        subtype_rules: Dict[int, Dict],
        confidence_threshold: float = 0.6
    ):
        """
        Initialize taxonomy filter.
        
        Args:
            subtype_rules: Rules defining each fraud subtype's key features
            confidence_threshold: Minimum consistency score
        """
        self.subtype_rules = subtype_rules
        self.confidence_threshold = confidence_threshold
        
        logger.info("Initialized Taxonomy Filter")
    
    def filter(
        self,
        synthetic_data: np.ndarray,
        target_subtype: int,
        feature_names: List[str]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Filter synthetic data based on taxonomy consistency.
        
        Args:
            synthetic_data: Synthetic feature data
            target_subtype: Target fraud subtype
            feature_names: Names of features
        
        Returns:
            Tuple of (passed_data, failed_data, consistency_scores)
        """
        if target_subtype not in self.subtype_rules:
            logger.warning(f"No rules defined for subtype {target_subtype}, skipping taxonomy filter")
            return synthetic_data, np.array([]), np.ones(len(synthetic_data))
        
        rules = self.subtype_rules[target_subtype]
        consistency_scores = np.zeros(len(synthetic_data))
        
        # Convert to DataFrame for easier feature access
        df = pd.DataFrame(synthetic_data, columns=feature_names)
        
        # Evaluate consistency with subtype-defining rules
        for i, row in df.iterrows():
            score = self._evaluate_consistency(row, rules)
            consistency_scores[i] = score
        
        # Apply threshold
        passed_mask = consistency_scores >= self.confidence_threshold
        passed_data = synthetic_data[passed_mask]
        failed_data = synthetic_data[~passed_mask]
        
        pass_rate = len(passed_data) / len(synthetic_data) * 100
        logger.info(
            f"Taxonomy filter: {len(passed_data)}/{len(synthetic_data)} passed "
            f"({pass_rate:.1f}%)"
        )
        
        return passed_data, failed_data, consistency_scores
    
    def _evaluate_consistency(
        self,
        record: pd.Series,
        rules: Dict
    ) -> float:
        """
        Evaluate consistency score for a single record.
        
        Args:
            record: Single record
            rules: Subtype-specific rules
        
        Returns:
            Consistency score [0, 1]
        """
        # Placeholder implementation - would need actual rule evaluation logic
        # based on fraud subtype taxonomy
        
        key_features = rules.get('key_features', [])
        
        if not key_features:
            return 1.0
        
        # Simple heuristic: check if key features have non-default values
        score = 0.0
        for feature in key_features:
            if feature in record:
                # Feature present and non-zero (simplified check)
                if pd.notna(record[feature]) and record[feature] != 0:
                    score += 1.0
        
        return score / len(key_features) if key_features else 1.0


class QualityControlPipeline:
    """
    Complete quality control pipeline.
    
    Runs all three filters in sequence and returns only records
    that pass all checks.
    """
    
    def __init__(
        self,
        realism_filter: RealismFilter,
        novelty_filter: NoveltyFilter,
        taxonomy_filter: TaxonomyFilter,
        verbose: bool = True
    ):
        """
        Initialize QC pipeline.
        
        Args:
            realism_filter: Realism filter instance
            novelty_filter: Novelty filter instance
            taxonomy_filter: Taxonomy filter instance
            verbose: Whether to log detailed statistics
        """
        self.realism_filter = realism_filter
        self.novelty_filter = novelty_filter
        self.taxonomy_filter = taxonomy_filter
        self.verbose = verbose
        
        logger.info("Initialized Quality Control Pipeline")
    
    def filter(
        self,
        synthetic_data: np.ndarray,
        target_subtype: int,
        feature_names: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Run complete QC pipeline.
        
        Args:
            synthetic_data: Synthetic feature data
            target_subtype: Target fraud subtype
            feature_names: Feature names (for taxonomy filter)
        
        Returns:
            Tuple of (passed_data, filter_stats)
        """
        initial_count = len(synthetic_data)
        logger.info(f"Starting QC pipeline on {initial_count} synthetic records")
        
        stats = {
            'initial_count': initial_count,
            'realism_passed': 0,
            'novelty_passed': 0,
            'taxonomy_passed': 0,
            'final_count': 0
        }
        
        # Stage 1: Realism filter
        data_after_realism, _, realism_scores = self.realism_filter.filter(
            synthetic_data, target_subtype
        )
        stats['realism_passed'] = len(data_after_realism)
        
        if len(data_after_realism) == 0:
            logger.warning("No records passed realism filter")
            return np.array([]), stats
        
        # Stage 2: Novelty filter
        data_after_novelty, _, novelty_scores = self.novelty_filter.filter(
            data_after_realism
        )
        stats['novelty_passed'] = len(data_after_novelty)
        
        if len(data_after_novelty) == 0:
            logger.warning("No records passed novelty filter")
            return np.array([]), stats
        
        # Stage 3: Taxonomy filter
        if feature_names is not None:
            final_data, _, taxonomy_scores = self.taxonomy_filter.filter(
                data_after_novelty, target_subtype, feature_names
            )
            stats['taxonomy_passed'] = len(final_data)
        else:
            final_data = data_after_novelty
            stats['taxonomy_passed'] = len(final_data)
        
        stats['final_count'] = len(final_data)
        overall_pass_rate = len(final_data) / initial_count * 100
        
        logger.info(
            f"QC pipeline complete: {len(final_data)}/{initial_count} passed "
            f"({overall_pass_rate:.1f}%)"
        )
        
        return final_data, stats
