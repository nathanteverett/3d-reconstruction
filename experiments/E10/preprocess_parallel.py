"""Schedule unchanged per-image processors concurrently; preserve batch order."""
import torch
from transformers.image_processing_base import BatchFeature


def preprocess(processor, images, pool=None, boxes=None):
    kwargs = {'boxes': boxes} if boxes is not None else {}
    if pool is None:
        return processor(images=images, return_tensors='pt', **kwargs)

    def one(index):
        args = {'boxes': [boxes[index]]} if boxes is not None else {}
        return processor(images=[images[index]], return_tensors='pt', **args)

    items = list(pool.map(one, range(len(images))))
    keys = set(items[0])
    if not all(set(item) == keys for item in items):
        raise ValueError('Inconsistent processor batch fields')
    return BatchFeature({key: torch.cat([item[key] for item in items], dim=0) for key in keys})
