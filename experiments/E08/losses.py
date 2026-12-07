"""Native-time supervised motion loss; no smoothing or low-speed prior."""
import torch


def velocity_mse(prediction, target, valid, fps):
    if prediction.shape != target.shape or valid.shape != prediction.shape[:-1]:
        raise ValueError('Mismatched pose/validity shapes')
    if fps.shape != (len(prediction),) or not bool(torch.isfinite(fps).all()) or not bool((fps > 0).all()):
        raise ValueError('One positive native frame rate is required per window')
    pairs = valid[:, 1:] & valid[:, :-1]
    if not bool(pairs.any()):
        raise ValueError('No valid adjacent reference pairs')
    # Index BEFORE subtraction: invalid reference NaNs must never enter autograd.
    delta = (prediction[:, 1:][pairs] - prediction[:, :-1][pairs]
             - (target[:, 1:][pairs] - target[:, :-1][pairs]))
    rates = fps[:, None, None].expand_as(pairs)[pairs]
    return (delta * rates[:, None]).square().mean(), int(pairs.sum()) * 3


def acceleration_penalty(prediction, valid, fps):
    """Squared predicted acceleration: a constant-velocity prior, not label matching."""
    if prediction.ndim != 4 or prediction.shape[-1] != 3 or valid.shape != prediction.shape[:-1]:
        raise ValueError('Mismatched pose/validity shapes')
    if fps.shape != (len(prediction),) or not bool(torch.isfinite(fps).all()) or not bool((fps > 0).all()):
        raise ValueError('One positive native frame rate is required per window')
    triples = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
    if not bool(triples.any()):
        raise ValueError('No valid adjacent reference triples')
    second = prediction[:, 2:][triples] - 2*prediction[:, 1:-1][triples] + prediction[:, :-2][triples]
    rates = fps[:, None, None].expand_as(triples)[triples]
    return (second * rates[:, None].square()).square().mean(), int(triples.sum())*3
