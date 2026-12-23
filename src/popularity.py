"""Training-only empirical-Bayes CTR for users with no click history."""
import json
from pathlib import Path


class ColdStartPrior:
    def __init__(self, filename, article_strength=50.0):
        self.data = json.loads(Path(filename).read_text())
        self.article_strength = float(article_strength)
        if self.article_strength <= 0:
            raise ValueError('article_strength must be positive')

    def score(self, nid, category, subcategory):
        exposure, clicks = self.data['global']
        rate = clicks / max(1, exposure)
        exposure, clicks = self.data['categories'].get(category, [0, 0])
        rate = (clicks + 1000 * rate) / (exposure + 1000)
        exposure, clicks = self.data['subcategories'].get(category + '\t' + subcategory, [0, 0])
        rate = (clicks + 500 * rate) / (exposure + 500)
        exposure, clicks = self.data['news'].get(nid, [0, 0])
        return (clicks + self.article_strength * rate) / (exposure + self.article_strength)


def load_cold_prior(config):
    if not config.get('cold_prior_path'):
        return None
    return ColdStartPrior(config.cold_prior_path, config.get('cold_prior_strength', 50))
