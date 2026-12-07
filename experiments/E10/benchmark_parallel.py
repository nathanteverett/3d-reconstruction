"""Run the existing timing harness with equivalent concurrent CPU preprocessing."""
import concurrent.futures
import json
import sys
from pathlib import Path

import benchmark_frontend as harness
from preprocess_parallel import preprocess
import torch


def main():
    original = harness.AutoImageProcessor
    processors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        class Processor:
            def __init__(self, processor):
                self.processor = processor
                self.verified = set()
                processors.append(self)

            def __getattr__(self, name):
                return getattr(self.processor, name)

            def __call__(self, *, images, return_tensors, boxes=None):
                if return_tensors != 'pt':
                    raise ValueError('This benchmark expects tensor inputs')
                result = preprocess(self.processor, images, pool, boxes)
                if len(images) not in self.verified:
                    expected = preprocess(self.processor, images, boxes=boxes)
                    if set(result) != set(expected) or not all(torch.equal(result[k], expected[k]) for k in result):
                        raise AssertionError('Concurrent preprocessing changed the model inputs')
                    self.verified.add(len(images))
                return result

        class Factory:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                return Processor(original.from_pretrained(*args, **kwargs))

        harness.AutoImageProcessor = Factory
        harness.main()
        output = Path(sys.argv[sys.argv.index('--output')+1])
        result = json.loads(output.read_text())
        result['preprocessing'] = {'workers': 4, 'bitwise_equal_on_each_warmup_batch': True,
                                   'verified_batch_sizes_by_processor': [sorted(p.verified) for p in processors]}
        output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
