import json
from pathlib import Path
from typing import Dict, List


class DataManager:
    
    def __init__(self, data_path: str):
        self.dataset = self._load_dataset(data_path)
        print(f"✓ Dataset loaded: {len(self.dataset)} samples")
    
    def _load_dataset(self, path: str) -> List[Dict]:
        """Load dataset from JSON file
        
        Args:
            path: Path to dataset file
        
        Returns:
            List of sample dictionaries
        """
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("Dataset must be a list")
            return data
        except Exception as e:
            print(f"❌ Failed to load dataset {path}: {e}")
            return []
    
    def get_dev_iterator(self, batch_size: int = 64):
        """Return mini-batch iterator for dataset
        
        Args:
            batch_size: Batch size
        
        Yields:
            (batch, batch_idx, total_batches)
        """
        return self._batch_iterator(self.dataset, batch_size)
    
    @staticmethod
    def _batch_iterator(dataset: List[Dict], batch_size: int):
        total_batches = (len(dataset) + batch_size - 1) // batch_size
        
        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(dataset))
            batch = dataset[start_idx:end_idx]
            yield batch, batch_idx, total_batches
