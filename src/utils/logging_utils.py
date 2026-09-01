"""
Logging and experiment tracking utilities.
"""
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


def setup_logger(
    name: str,
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
    console: bool = True
) -> logging.Logger:
    """
    Set up a logger with file and console handlers.
    
    Args:
        name: Logger name
        log_file: Path to log file (optional)
        level: Logging level
        console: Whether to add console handler
    
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Add file handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    
    # Add console handler
    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    
    return logger


def log_metrics(
    logger: logging.Logger,
    metrics: Dict[str, Any],
    prefix: str = "",
    step: Optional[int] = None
):
    """
    Log metrics in a formatted way.
    
    Args:
        logger: Logger instance
        metrics: Dictionary of metric names and values
        prefix: Prefix for metric names
        step: Training step/epoch (optional)
    """
    step_str = f"[Step {step}] " if step is not None else ""
    prefix_str = f"{prefix}/" if prefix else ""
    
    metric_strs = [f"{prefix_str}{k}: {v:.4f}" if isinstance(v, float) else f"{prefix_str}{k}: {v}"
                   for k, v in metrics.items()]
    
    logger.info(f"{step_str}{', '.join(metric_strs)}")


class ExperimentTracker:
    """
    Simple experiment tracking for model training.
    """
    
    def __init__(self, experiment_name: str, output_dir: Path):
        """
        Initialize experiment tracker.
        
        Args:
            experiment_name: Name of the experiment
            output_dir: Directory to save results
        """
        self.experiment_name = experiment_name
        self.output_dir = output_dir / experiment_name / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = setup_logger(
            experiment_name,
            log_file=self.output_dir / "experiment.log"
        )
        
        self.metrics_history = []
        
    def log_params(self, params: Dict[str, Any]):
        """Log experiment parameters."""
        self.logger.info(f"Experiment parameters: {params}")
        
    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """Log metrics for a training step."""
        log_metrics(self.logger, metrics, step=step)
        self.metrics_history.append({
            'step': step,
            'timestamp': datetime.now().isoformat(),
            **metrics
        })
        
    def save_artifact(self, artifact: Any, name: str):
        """Save an artifact (model, figure, etc.)."""
        artifact_path = self.output_dir / name
        self.logger.info(f"Saved artifact: {artifact_path}")
        # Implementation depends on artifact type
        
    def finish(self):
        """Finalize experiment tracking."""
        self.logger.info(f"Experiment complete. Results saved to {self.output_dir}")
