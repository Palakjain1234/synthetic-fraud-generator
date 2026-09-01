"""
Validators for fraud subtype structure.

Before full training, validate that fraud data actually separates
into distinct, recognizable subtypes.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
import logging

logger = logging.getLogger(__name__)


class SubtypeStructureValidator:
    """
    Validate that fraud data has meaningful subtype structure.
    
    This addresses the open risk: "whether BAF's fraud population
    actually separates into distinct, recognizable subtypes".
    """
    
    def __init__(
        self,
        n_subtypes: int = 5,
        random_state: int = 42
    ):
        """
        Initialize validator.
        
        Args:
            n_subtypes: Expected number of fraud subtypes
            random_state: Random seed
        """
        self.n_subtypes = n_subtypes
        self.random_state = random_state
        
        logger.info(f"Initialized Subtype Validator (n_subtypes={n_subtypes})")
    
    def validate(
        self,
        fraud_data: pd.DataFrame,
        weak_labels: Optional[np.ndarray] = None,
        feature_cols: Optional[List[str]] = None
    ) -> Dict[str, any]:
        """
        Run complete validation pipeline.
        
        Args:
            fraud_data: Fraud records only
            weak_labels: Optional weak/heuristic labels for subtypes
            feature_cols: Feature columns to use
        
        Returns:
            Validation results dictionary
        """
        logger.info(f"Validating subtype structure on {len(fraud_data)} fraud records")
        
        results = {
            'n_samples': len(fraud_data),
            'n_features': len(feature_cols) if feature_cols else len(fraud_data.columns)
        }
        
        # Prepare data
        if feature_cols:
            X = fraud_data[feature_cols].values
        else:
            X = fraud_data.values
        
        # Test 1: K-means clustering quality
        logger.info("Test 1: K-means clustering quality")
        kmeans_results = self._test_kmeans_quality(X)
        results['kmeans'] = kmeans_results
        
        # Test 2: Weak label agreement (if available)
        if weak_labels is not None:
            logger.info("Test 2: Weak label agreement")
            agreement_results = self._test_weak_label_agreement(X, weak_labels)
            results['weak_label_agreement'] = agreement_results
        
        # Test 3: Dimensionality reduction visualization
        logger.info("Test 3: PCA visualization")
        pca_results = self._test_pca_separation(X, weak_labels)
        results['pca'] = pca_results
        
        # Overall validation decision
        results['is_valid'] = self._make_validation_decision(results)
        
        logger.info(f"Validation complete: is_valid={results['is_valid']}")
        
        return results
    
    def _test_kmeans_quality(self, X: np.ndarray) -> Dict[str, float]:
        """
        Test clustering quality using K-means.
        
        Args:
            X: Feature data
        
        Returns:
            Clustering quality metrics
        """
        kmeans = KMeans(
            n_clusters=self.n_subtypes,
            random_state=self.random_state,
            n_init=10
        )
        labels = kmeans.fit_predict(X)
        
        # Compute metrics
        silhouette = silhouette_score(X, labels)
        inertia = kmeans.inertia_
        
        # Also test range of k values
        silhouette_scores = []
        for k in range(2, min(10, self.n_subtypes + 5)):
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels_k = km.fit_predict(X)
            sil_k = silhouette_score(X, labels_k)
            silhouette_scores.append((k, sil_k))
        
        best_k = max(silhouette_scores, key=lambda x: x[1])[0]
        
        results = {
            'silhouette': silhouette,
            'inertia': inertia,
            'best_k': best_k,
            'silhouette_scores': silhouette_scores
        }
        
        logger.info(f"K-means: silhouette={silhouette:.4f}, best_k={best_k}")
        
        return results
    
    def _test_weak_label_agreement(
        self,
        X: np.ndarray,
        weak_labels: np.ndarray
    ) -> Dict[str, float]:
        """
        Test agreement between K-means and weak heuristic labels.
        
        Args:
            X: Feature data
            weak_labels: Weak/heuristic subtype labels
        
        Returns:
            Agreement metrics
        """
        kmeans = KMeans(
            n_clusters=self.n_subtypes,
            random_state=self.random_state,
            n_init=10
        )
        kmeans_labels = kmeans.fit_predict(X)
        
        # Adjusted Rand Index (measures agreement)
        ari = adjusted_rand_score(weak_labels, kmeans_labels)
        
        results = {
            'adjusted_rand_index': ari,
            'n_weak_labels': len(np.unique(weak_labels)),
            'n_kmeans_clusters': len(np.unique(kmeans_labels))
        }
        
        logger.info(f"Weak label agreement: ARI={ari:.4f}")
        
        return results
    
    def _test_pca_separation(
        self,
        X: np.ndarray,
        labels: Optional[np.ndarray] = None
    ) -> Dict[str, any]:
        """
        Test visual separation in reduced dimensions.
        
        Args:
            X: Feature data
            labels: Optional labels for coloring
        
        Returns:
            PCA results
        """
        pca = PCA(n_components=min(10, X.shape[1]))
        X_pca = pca.fit_transform(X)
        
        results = {
            'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
            'cumulative_variance': np.cumsum(pca.explained_variance_ratio_).tolist(),
            'n_components_95': np.argmax(np.cumsum(pca.explained_variance_ratio_) >= 0.95) + 1
        }
        
        # If labels available, compute separation in PC space
        if labels is not None:
            pc2_data = X_pca[:, :2]
            silhouette_pc2 = silhouette_score(pc2_data, labels)
            results['silhouette_pc2'] = silhouette_pc2
        
        logger.info(f"PCA: 2 components explain {results['cumulative_variance'][1]:.2%} variance")
        
        return results
    
    def _make_validation_decision(self, results: Dict) -> bool:
        """
        Make overall validation decision based on test results.
        
        Args:
            results: Combined validation results
        
        Returns:
            True if subtype structure is valid
        """
        # Criteria for valid subtype structure:
        # 1. Silhouette score > 0.2 (weak but present clustering)
        # 2. Best k matches or is close to expected n_subtypes
        # 3. If weak labels available, ARI > 0.1
        
        silhouette = results['kmeans']['silhouette']
        best_k = results['kmeans']['best_k']
        
        # Check clustering quality
        has_clustering = silhouette > 0.2
        
        # Check k is reasonable
        k_reasonable = abs(best_k - self.n_subtypes) <= 2
        
        # Check weak label agreement if available
        if 'weak_label_agreement' in results:
            ari = results['weak_label_agreement']['adjusted_rand_index']
            has_agreement = ari > 0.1
        else:
            has_agreement = True  # Skip this check if no weak labels
        
        is_valid = has_clustering and k_reasonable and has_agreement
        
        logger.info(
            f"Validation decision: has_clustering={has_clustering}, "
            f"k_reasonable={k_reasonable}, has_agreement={has_agreement}"
        )
        
        return is_valid
    
    def generate_weak_labels_from_heuristics(
        self,
        data: pd.DataFrame,
        heuristics: Dict[str, Dict]
    ) -> np.ndarray:
        """
        Generate weak labels based on feature heuristics.
        
        Args:
            data: Fraud data
            heuristics: Dictionary of subtype heuristics
                Format: {subtype_name: {'feature': threshold}}
        
        Returns:
            Weak label array
        """
        labels = np.zeros(len(data), dtype=int)
        
        for subtype_idx, (subtype_name, rules) in enumerate(heuristics.items()):
            mask = np.ones(len(data), dtype=bool)
            
            for feature, condition in rules.items():
                if feature in data.columns:
                    if callable(condition):
                        mask &= condition(data[feature])
                    else:
                        # Assume threshold comparison
                        mask &= data[feature] > condition
            
            labels[mask] = subtype_idx
        
        logger.info(f"Generated weak labels: {np.bincount(labels)}")
        
        return labels
