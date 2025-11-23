"""
ML Common Taxonomy
Category taxonomy loader and manager.
"""
import json
from typing import Dict, List, Any
from pathlib import Path
from .interfaces import ITaxonomyLoader


class TaxonomyLoader(ITaxonomyLoader):
    """
    Taxonomy loader from JSON configuration.
    Supports hot-reloading (OCP principle).
    """
    
    def __init__(self, taxonomy_path: str = None):
        """
        Initialize taxonomy loader.
        
        Args:
            taxonomy_path: Path to taxonomy.json file
        """
        self.taxonomy_path = taxonomy_path or self._default_path()
        self.taxonomy = self.load_taxonomy(self.taxonomy_path)
    
    def _default_path(self) -> str:
        """Get default taxonomy path."""
        return str(Path(__file__).parent / 'taxonomy.json')
    
    def load_taxonomy(self, path: str) -> Dict[str, Any]:
        """
        Load taxonomy from JSON file.
        
        Args:
            path: Path to taxonomy file
        
        Returns:
            Taxonomy dictionary
        """
        with open(path, 'r') as f:
            return json.load(f)
    
    def reload(self):
        """Reload taxonomy from file (hot-reload support)."""
        self.taxonomy = self.load_taxonomy(self.taxonomy_path)
    
    def get_categories(self) -> List[str]:
        """Get flat list of all category names."""
        categories = []
        for category in self.taxonomy.get('categories', []):
            categories.append(category['name'])
            # Include subcategories
            if 'subcategories' in category:
                categories.extend(category['subcategories'])
        return categories
    
    def get_category_hierarchy(self) -> Dict[str, Any]:
        """Get full category hierarchy."""
        return self.taxonomy
    
    def get_category_description(self, category_name: str) -> str:
        """Get description for a specific category."""
        for category in self.taxonomy.get('categories', []):
            if category['name'] == category_name:
                return category.get('description', '')
        return ''
    
    def get_category_examples(self, category_name: str) -> List[str]:
        """Get example merchants/keywords for a category."""
        for category in self.taxonomy.get('categories', []):
            if category['name'] == category_name:
                return category.get('examples', [])
        return []

