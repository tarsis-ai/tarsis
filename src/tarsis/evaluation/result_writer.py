"""
Result writer for SWE-bench evaluation.

Writes predictions to JSONL format required by SWE-bench.
"""

import json
import logging
from typing import Optional, Dict, Any
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class ResultWriter:
    """
    Writes SWE-bench predictions to JSONL file.

    Format required by SWE-bench:
    {
        "instance_id": "owner__repo-number",
        "model_name_or_path": "model-identifier",
        "model_patch": "diff --git a/..."
    }
    """

    def __init__(self, output_path: str, model_name: str = "tarsis"):
        """
        Initialize result writer.

        Args:
            output_path: Path to output JSONL file
            model_name: Model identifier for predictions
        """
        self.output_path = Path(output_path)
        self.model_name = model_name
        self.predictions_written = 0

        # Create output directory if needed
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Create or truncate output file
        if not self.output_path.exists():
            self.output_path.touch()
            logger.info(f"Created output file: {self.output_path}")

        # Create metadata file
        self.metadata_path = self.output_path.with_suffix('.meta.json')
        self._init_metadata()

    def _init_metadata(self):
        """Initialize metadata file."""
        metadata = {
            "model_name": self.model_name,
            "created_at": datetime.now().isoformat(),
            "predictions_written": 0,
            "instances_success": 0,
            "instances_failed": 0,
            "instances_empty": 0
        }
        with open(self.metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Created metadata file: {self.metadata_path}")

    def write_prediction(
        self,
        instance_id: str,
        model_patch: Optional[str],
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Write a single prediction to the JSONL file.

        Args:
            instance_id: SWE-bench instance ID
            model_patch: Generated patch (unified diff)
            metadata: Additional metadata (for logging only)

        Returns:
            True if successfully written, False otherwise
        """
        try:
            # Create prediction in SWE-bench format
            prediction = {
                "instance_id": instance_id,
                "model_name_or_path": self.model_name,
                "model_patch": model_patch if model_patch else ""
            }

            # Append to JSONL file
            with open(self.output_path, 'a') as f:
                f.write(json.dumps(prediction) + '\n')

            self.predictions_written += 1

            # Update metadata
            self._update_metadata(instance_id, model_patch, metadata)

            # Log result
            if model_patch:
                patch_lines = len(model_patch.split('\n'))
                logger.info(
                    f"✅ Wrote prediction for {instance_id} "
                    f"({patch_lines} lines)"
                )
            else:
                logger.warning(f"⚠️ Wrote empty prediction for {instance_id}")

            return True

        except Exception as e:
            logger.error(f"Failed to write prediction for {instance_id}: {e}")
            return False

    def _update_metadata(
        self,
        instance_id: str,
        model_patch: Optional[str],
        extra_metadata: Optional[Dict[str, Any]]
    ):
        """Update metadata file with prediction info."""
        try:
            # Read current metadata
            with open(self.metadata_path, 'r') as f:
                metadata = json.load(f)

            # Update counts
            metadata["predictions_written"] = self.predictions_written
            metadata["last_updated"] = datetime.now().isoformat()

            if model_patch:
                metadata["instances_success"] = metadata.get("instances_success", 0) + 1
            else:
                metadata["instances_empty"] = metadata.get("instances_empty", 0) + 1

            # Store per-instance metadata
            if "instances" not in metadata:
                metadata["instances"] = {}

            instance_meta = {
                "has_patch": bool(model_patch),
                "patch_size": len(model_patch) if model_patch else 0,
                "timestamp": datetime.now().isoformat()
            }

            if extra_metadata:
                instance_meta.update(extra_metadata)

            metadata["instances"][instance_id] = instance_meta

            # Write updated metadata
            with open(self.metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)

        except Exception as e:
            logger.warning(f"Failed to update metadata: {e}")

    def get_completed_instances(self) -> set:
        """
        Get set of instance IDs that have already been written.

        Returns:
            Set of instance IDs
        """
        completed = set()

        if not self.output_path.exists():
            return completed

        try:
            with open(self.output_path, 'r') as f:
                for line in f:
                    if line.strip():
                        prediction = json.loads(line)
                        completed.add(prediction["instance_id"])
        except Exception as e:
            logger.error(f"Failed to read completed instances: {e}")

        return completed

    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics.

        Returns:
            Dictionary with summary statistics
        """
        try:
            with open(self.metadata_path, 'r') as f:
                metadata = json.load(f)
            return {
                "total_predictions": metadata.get("predictions_written", 0),
                "successful": metadata.get("instances_success", 0),
                "empty": metadata.get("instances_empty", 0),
                "failed": metadata.get("instances_failed", 0)
            }
        except Exception:
            return {
                "total_predictions": self.predictions_written,
                "successful": 0,
                "empty": 0,
                "failed": 0
            }
