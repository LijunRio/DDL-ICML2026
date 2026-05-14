"""
Prompt population management module
"""

from typing import Dict, List, Tuple


class PromptPopulation:
    """Maintain prompt population and distribution information"""
    
    def __init__(self):
        """Initialize prompt population"""
        self.population = {}
        self.generation = 0
    
    def add_prompt(self, name: str, text: str, score: float = None, source: str = None):
        """Add prompt to population"""
        self.population[name] = {
            'text': text,
            'score': score,
            'source': source,
            'generation': self.generation
        }
    
    def get_top_prompts(self, k: int = 5) -> List[Tuple[str, Dict]]:
        """Get top k prompts by score"""
        sorted_prompts = sorted(
            self.population.items(),
            key=lambda x: x[1].get('score', -float('inf')),
            reverse=True
        )
        return sorted_prompts[:k]
    
    def get_bottom_prompts(self, k: int = 5) -> List[Tuple[str, Dict]]:
        """Get bottom k prompts by score"""
        sorted_prompts = sorted(
            self.population.items(),
            key=lambda x: x[1].get('score', float('inf'))
        )
        return sorted_prompts[:k]
    
    def get_distribution_stats(self) -> Dict:
        """Get population statistics"""
        scores = [p.get('score', 0) for p in self.population.values() if p.get('score') is not None]
        
        if not scores:
            return {'count': 0}
        
        # Calculate basic statistics
        mean = sum(scores) / len(scores)
        std = (sum((s - mean)**2 for s in scores) / len(scores))**0.5
        
        # Get variance of Top-k (convergence metric)
        sorted_scores = sorted(scores, reverse=True)
        top_3_scores = sorted_scores[:3]
        top_5_scores = sorted_scores[:5]
        
        top_3_std = (sum((s - sum(top_3_scores)/len(top_3_scores))**2 for s in top_3_scores) / len(top_3_scores))**0.5 if len(top_3_scores) > 0 else 0
        top_5_std = (sum((s - sum(top_5_scores)/len(top_5_scores))**2 for s in top_5_scores) / len(top_5_scores))**0.5 if len(top_5_scores) > 0 else 0
        
        return {
            'count': len(scores),
            'mean': mean,
            'min': min(scores),
            'max': max(scores),
            'std': std,
            'top_3_std': top_3_std,
            'top_5_std': top_5_std,
            'top_3_scores': top_3_scores,
            'top_5_scores': top_5_scores
        }
