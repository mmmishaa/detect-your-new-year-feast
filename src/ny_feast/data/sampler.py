import torch
import random
from collections import defaultdict
import math

class BalancedDomainSampler(torch.utils.data.Sampler):

    def __init__(self, sources, classes_ids, domain_ratios, epoch_size, rfs_thresholds, max_repeats, seed=42):

        super().__init__()

        self.rng = random.Random(seed)

        assert abs(sum(domain_ratios.values()) - 1) < 1e-6

        self.sources = sources
        self.epoch_size = epoch_size
        self.seed = seed
        self.domain_ratios = domain_ratios
        self.classes_ids = classes_ids

        self.stat = {"before_rfs": {}, "after_rfs": {}}

        self.cursors = {domain: 0 for domain in domain_ratios}
        self.domains_ids = {domain: [] for domain in domain_ratios}

        for idx in range(len(sources)):
            self.domains_ids[sources[idx]].append(idx)

        for domain, ids in self.domains_ids.items():
            assert len(ids) > 0, f"Empty domain: {domain}"
            threshold = rfs_thresholds[domain]
            max_repeat = max_repeats[domain]
            if threshold > 0:
                ids = self._apply_rfs(domain, ids, threshold, max_repeat)
            self.domains_ids[domain] = ids
            self.rng.shuffle(self.domains_ids[domain])

    def _apply_rfs(self, domain, ids, threshold, max_repeat):
        class_counts = defaultdict(int)
        expanded_ids = []
        for idx in ids:
            classes_on_idx = set(self.classes_ids[idx])
            for c in classes_on_idx:
                class_counts[c] += 1
        class_repeats = {c: min(max_repeat, max(1.0, math.sqrt(threshold / (c_count / len(ids))))) for c, c_count in class_counts.items()}
        self.stat["before_rfs"][domain] = class_counts
        for idx in ids:
            classes_on_idx = self.classes_ids[idx]
            r_i = max((class_repeats[c] for c in classes_on_idx), default=1.0)
            expanded_ids += [idx] * int(r_i)
            if self.rng.random() < (r_i - int(r_i)):
                expanded_ids += [idx]
        after_class_counts = defaultdict(int)
        for idx in expanded_ids:
            classes_on_idx = set(self.classes_ids[idx])
            for c in classes_on_idx:
                after_class_counts[c] += 1
        self.stat["after_rfs"][domain] = after_class_counts
        return expanded_ids

    def _take(self, domain, count):
        samples = []
        cursor = self.cursors[domain]
        while count != 0:
            add = self.domains_ids[domain][cursor : cursor + count]
            if cursor + len(add) < len(self.domains_ids[domain]):
                cursor = cursor + len(add)
            else:
                cursor = 0
                self.rng.shuffle(self.domains_ids[domain])
            count -= len(add)
            samples.extend(add)
        self.cursors[domain] = cursor
        return samples
            
    def __iter__(self):
        current_epoch = []
        for i, (domain, domain_ratio) in enumerate(self.domain_ratios.items()):
            if i == len(self.domain_ratios) - 1:
                count = self.epoch_size - len(current_epoch)
            else:
                count = int(self.epoch_size * domain_ratio)
            current_epoch.extend(self._take(domain, count))
        self.rng.shuffle(current_epoch)
        return iter(current_epoch)
    
    def __len__(self):
        return self.epoch_size

