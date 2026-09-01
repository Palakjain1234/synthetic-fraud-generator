"""
Row completion using LLM-based tabular generation (GReaT/be_great).

Engine A takes a partial input row (2-3 seed fields) and completes
the remaining fields with logical consistency.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
from pathlib import Path
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class RowCompletionEngine(ABC):
    """Abstract base class for row completion engines."""
    
    @abstractmethod
    def train(self, data: pd.DataFrame, **kwargs):
        """Train the row completion model."""
        pass
    
    @abstractmethod
    def complete_row(
        self,
        partial_row: Dict[str, Any],
        num_samples: int = 1,
        temperature: float = 0.7
    ) -> pd.DataFrame:
        """Complete partial row(s)."""
        pass
    
    @abstractmethod
    def save(self, path: Path):
        """Save trained model."""
        pass
    
    @abstractmethod
    def load(self, path: Path):
        """Load trained model."""
        pass


class GReaTRowCompletion(RowCompletionEngine):
    """
    Row completion using GReaT (Generation of Realistic Tabular data).
    
    GReaT is an LLM-based approach that fine-tunes a language model
    on tabular data represented as text.
    """
    
    def __init__(
        self,
        llm_model: str = "distilgpt2",
        batch_size: int = 8,
        epochs: int = 100,
        max_length: int = 512
    ):
        """
        Initialize GReaT row completion engine.
        
        Args:
            llm_model: Base language model to use
            batch_size: Training batch size
            epochs: Number of training epochs
            max_length: Maximum sequence length
        """
        self.llm_model = llm_model
        self.batch_size = batch_size
        self.epochs = epochs
        self.max_length = max_length
        self.model = None
        self.feature_names = None
        
        logger.info(f"Initialized GReaT engine with model: {llm_model}")
    
    def train(
        self,
        data: pd.DataFrame,
        save_steps: int = 500,
        logging_steps: int = 100,
        **kwargs
    ):
        """
        Train GReaT model on tabular data.
        
        Args:
            data: Training dataframe
            save_steps: Save checkpoint every N steps
            logging_steps: Log metrics every N steps
        """
        try:
            from be_great import GReaT
        except ImportError:
            logger.error("be_great not installed. Install with: pip install be-great")
            raise
        
        logger.info(f"Training GReaT model on {len(data)} records with {len(data.columns)} features")
        
        self.feature_names = list(data.columns)
        
        # Initialize GReaT model
        self.model = GReaT(
            llm=self.llm_model,
            batch_size=self.batch_size,
            epochs=self.epochs,
            max_length=self.max_length,
            save_steps=save_steps,
            logging_steps=logging_steps
        )
        
        # Train the model
        self.model.fit(data)
        
        logger.info("Training complete")
    
    def complete_row(
        self,
        partial_row: Dict[str, Any],
        num_samples: int = 1,
        temperature: float = 0.7,
        max_retries: int = 3
    ) -> pd.DataFrame:
        """
        Complete a partial row using the trained GReaT model.
        
        Args:
            partial_row: Dictionary with known field values
            num_samples: Number of completions to generate
            temperature: Sampling temperature (higher = more diverse)
            max_retries: Maximum retry attempts for valid generation
        
        Returns:
            DataFrame with completed row(s)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        logger.info(f"Completing row with {len(partial_row)} seed fields: {list(partial_row.keys())}")
        
        # GReaT supports conditional generation
        # Convert partial row to conditioning format
        completed_rows = []
        
        for attempt in range(max_retries):
            try:
                # Generate samples conditioned on partial row
                samples = self.model.sample(
                    n_samples=num_samples,
                    start_col=list(partial_row.keys())[0],
                    start_col_dist=partial_row,
                    temperature=temperature
                )
                
                # Validate generated samples
                if self._validate_samples(samples, partial_row):
                    completed_rows = samples
                    break
                else:
                    logger.warning(f"Generated samples failed validation (attempt {attempt + 1}/{max_retries})")
                    
            except Exception as e:
                logger.error(f"Generation failed (attempt {attempt + 1}/{max_retries}): {e}")
        
        if not completed_rows:
            logger.error("Failed to generate valid samples after max retries")
            # Return partial row filled with medians as fallback
            completed_rows = self._fallback_completion(partial_row)
        
        logger.info(f"Successfully completed {len(completed_rows)} row(s)")
        return pd.DataFrame(completed_rows)
    
    def _validate_samples(
        self,
        samples: pd.DataFrame,
        partial_row: Dict[str, Any]
    ) -> bool:
        """
        Validate that generated samples meet basic consistency requirements.
        
        Args:
            samples: Generated samples
            partial_row: Original partial row
        
        Returns:
            True if samples are valid
        """
        # Check that seed fields match
        for field, value in partial_row.items():
            if field in samples.columns:
                if not all(samples[field] == value):
                    return False
        
        # Check for missing values
        if samples.isnull().any().any():
            return False
        
        # Check for reasonable value ranges (basic sanity)
        numeric_cols = samples.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if samples[col].std() == 0 and len(samples) > 1:
                # All values identical (suspicious for non-constant features)
                logger.warning(f"Generated column {col} has zero variance")
        
        return True
    
    def _fallback_completion(self, partial_row: Dict[str, Any]) -> pd.DataFrame:
        """
        Fallback completion using simple heuristics.
        
        Args:
            partial_row: Partial row dictionary
        
        Returns:
            Completed row as DataFrame
        """
        logger.warning("Using fallback completion")
        # This would need training data statistics stored during training
        # For now, return partial row with NaN for missing fields
        full_row = {field: np.nan for field in self.feature_names}
        full_row.update(partial_row)
        return pd.DataFrame([full_row])
    
    def save(self, path: Path):
        """
        Save trained model to disk.
        
        Args:
            path: Directory path to save model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path))
        logger.info(f"Model saved to {path}")
    
    def load(self, path: Path):
        """
        Load trained model from disk.
        
        Args:
            path: Directory path containing saved model
        """
        try:
            from be_great import GReaT
        except ImportError:
            logger.error("be_great not installed")
            raise
        
        if not path.exists():
            raise FileNotFoundError(f"Model path not found: {path}")
        
        self.model = GReaT.load_from_dir(str(path))
        logger.info(f"Model loaded from {path}")


class SimpleImputationCompletion(RowCompletionEngine):
    """
    Improved imputation engine that handles text and numerical data properly.
    Generates realistic synthetic data by sampling from original distributions.
    TEXT COLUMNS STAY AS TEXT - NO ENCODING!
    """
    
    def __init__(self):
        """Initialize engine."""
        self.feature_names = None
        self.reference_data = None
        self.numeric_cols = []
        self.text_cols = []
        self.text_values = {}  # Store unique text values
        self.medians = {}
        self.modes = {}
        self.stds = {}
    
    def train(self, data: pd.DataFrame, **kwargs):
        """Learn from training data - preserve original values AS TEXT."""
        logger.info(f"Training improved imputation engine on {len(data)} records")
        
        self.feature_names = list(data.columns)
        self.reference_data = data.copy()
        
        # Identify column types
        print("\n=== ENGINE TRAINING - ANALYZING COLUMNS ===")
        for col in data.columns:
            if pd.api.types.is_numeric_dtype(data[col]):
                self.numeric_cols.append(col)
                self.medians[col] = data[col].median()
                self.stds[col] = data[col].std()
                print(f"  NUMERIC: {col} - range [{data[col].min():.2f}, {data[col].max():.2f}]")
            else:
                self.text_cols.append(col)
                # Store unique text values for realistic generation
                unique_vals = data[col].dropna().unique()
                self.text_values[col] = list(unique_vals)
                mode_val = data[col].mode()
                self.modes[col] = mode_val[0] if not mode_val.empty else 'Unknown'
                print(f"  TEXT: {col} - {len(unique_vals)} unique values: {list(unique_vals[:5])}")
        
        logger.info(f"✅ Learned: {len(self.numeric_cols)} numeric, {len(self.text_cols)} text columns")
    
    def complete_row(
        self,
        partial_row: Dict[str, Any],
        num_samples: int = 1,
        temperature: float = 0.7
    ) -> pd.DataFrame:
        """Generate synthetic data by sampling and perturbing original data - KEEP TEXT AS TEXT!"""
        if self.reference_data is None:
            raise ValueError("Model not trained. Call train() first.")
        
        print(f"\n=== ENGINE GENERATING {num_samples} SAMPLES ===")
        
        samples = []
        for i in range(num_samples):
            # Start with a random row from reference
            base_idx = np.random.randint(0, len(self.reference_data))
            sample = self.reference_data.iloc[base_idx].to_dict()
            
            # For numeric columns: add controlled noise
            for col in self.numeric_cols:
                if col in sample:
                    mean_val = float(sample[col])
                    std_val = self.stds.get(col, 1.0)
                    # Add small gaussian noise (10% of std)
                    noise = np.random.normal(0, std_val * 0.1 * temperature)
                    sample[col] = mean_val + noise
                    
                    # Keep within original data range
                    min_val = self.reference_data[col].min()
                    max_val = self.reference_data[col].max()
                    sample[col] = np.clip(sample[col], min_val, max_val)
            
            # For text columns: randomly sample from original values - KEEP AS STRING!
            for col in self.text_cols:
                if col in self.text_values and len(self.text_values[col]) > 0:
                    # Sample from original text values
                    sample[col] = str(np.random.choice(self.text_values[col]))
                elif col in self.modes:
                    sample[col] = str(self.modes[col])
                else:
                    sample[col] = 'Unknown'
            
            samples.append(sample)
            
            # Debug first sample
            if i == 0:
                print("First generated sample:")
                for col, val in sample.items():
                    print(f"  {col}: {val} (type: {type(val).__name__})")
        
        result_df = pd.DataFrame(samples)
        
        # Ensure text columns are string type
        for col in self.text_cols:
            if col in result_df.columns:
                result_df[col] = result_df[col].astype(str)
        
        print(f"\n✅ Generated {len(result_df)} samples")
        print(f"Result dtypes:\n{result_df.dtypes}")
        
        # Verify text columns
        for col in self.text_cols:
            if col in result_df.columns:
                sample_vals = result_df[col].head(3).tolist()
                print(f"  TEXT COLUMN '{col}': {sample_vals}")
        
        return result_df
    
    def save(self, path: Path):
        """Save imputation statistics."""
        import pickle
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "imputation_stats.pkl", 'wb') as f:
            pickle.dump({
                'medians': self.medians,
                'modes': self.modes,
                'feature_names': self.feature_names
            }, f)
    
    def load(self, path: Path):
        """Load imputation statistics."""
        import pickle
        with open(path / "imputation_stats.pkl", 'rb') as f:
            data = pickle.load(f)
            self.medians = data['medians']
            self.modes = data['modes']
            self.feature_names = data['feature_names']
