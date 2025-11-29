"""
Simple JSON-based storage for caching simplifications
"""
import json
from pathlib import Path
from typing import Dict, Optional

class SimplificationCache:
    def __init__(self, cache_dir: str = "data/cache"):
        """Initialize cache"""
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "simplifications.json"

        # Load existing cache
        self.cache = self._load_cache()

    def _load_cache(self) -> Dict:
        """Load cache from disk"""
        if self.cache_file.exists():
            with open(self.cache_file, 'r') as f:
                return json.load(f)
        return {}

    def _save_cache(self):
        """Save cache to disk"""
        with open(self.cache_file, 'w') as f:
            json.dump(self.cache, f, indent=2)

    def get(self, term: str, level: int) -> Optional[str]:
        """Get cached simplification"""
        key = f"{term.lower()}_{level}"
        return self.cache.get(key)

    def set(self, term: str, level: int, simplification: str):
        """Cache a simplification"""
        key = f"{term.lower()}_{level}"
        self.cache[key] = simplification
        self._save_cache()

    def clear(self):
        """Clear all cache"""
        self.cache = {}
        self._save_cache()
