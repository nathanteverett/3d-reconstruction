"""S-T-S-T attention with the same weights/shapes and initialization as full attention."""
from reconstruction.model import Reconstructor as FullReconstructor


def spatial(block, tokens):
    batch, time, joints, width = tokens.shape
    return block(tokens.reshape(batch*time, joints, width)).reshape(batch, time, joints, width)


def temporal(block, tokens):
    batch, time, joints, width = tokens.shape
    joint_sequences = tokens.transpose(1, 2).reshape(batch*joints, time, width)
    return block(joint_sequences).reshape(batch, joints, time, width).transpose(1, 2)


class AlternatingReconstructor(FullReconstructor):
    """Four encoder blocks: each block has one attention operation and one FFN."""
    def __init__(self, context=27, joints=13, width=128, heads=4, blocks=4, ffn_expansion=4):
        if blocks != 4:
            raise ValueError('This experiment uses exactly four S-T-S-T blocks')
        super().__init__(context, joints, width, heads, blocks, ffn_expansion)

    def forward(self, observations):
        batch, time, joints, features = observations.shape
        if (time, joints, features) != (self.context, self.joints, 3):
            raise ValueError(f'Expected [B,{self.context},{self.joints},3], got {observations.shape}')
        tokens = self.input(observations) + self.joint_position + self.time_position
        for block, apply in zip(self.blocks, (spatial, temporal, spatial, temporal)):
            tokens = apply(block, tokens)
        return self.coordinates(self.norm(tokens))
