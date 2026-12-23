import torch
import random

class BalancedDomainSampler(torch.utils.data.Sampler):

    def __init__(self, sources, domain_ratios, epoch_size, seed=42):

        super().__init__()

        self.rng = random.Random(seed)

        assert abs(sum(domain_ratios.values()) - 1) < 1e-6

        self.sources = sources
        self.epoch_size = epoch_size
        self.seed = seed
        self.domain_ratios = domain_ratios

        self.cursors = {domain: 0 for domain in domain_ratios}
        self.domains_ids = {domain: [] for domain in domain_ratios}
        for idx in range(len(sources)):
            self.domains_ids[sources[idx]].append(idx)
        for domain, ids in self.domains_ids.items():
            assert len(ids) > 0, f"Empty domain: {domain}"
            self.rng.shuffle(ids)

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
        return len(self.epoch_size)

