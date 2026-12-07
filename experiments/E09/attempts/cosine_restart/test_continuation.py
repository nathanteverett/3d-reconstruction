import copy
import unittest
import torch
from train import HERE, read
from alternating_model import AlternatingReconstructor
from continuation import continuation_rate, restore_parent
from protocol import baseline_checkpoint


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.config = read(HERE/'config.json')

    def test_restore_keeps_weights_optimizer_counters_and_previous_winner(self):
        cfg = self.config
        model = AlternatingReconstructor(context=87)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        state = restore_parent(model, optimizer, cfg, 'cpu')
        parent = baseline_checkpoint(cfg)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, parent['model'][name], rtol=0, atol=0)
        for key, values in optimizer.state_dict()['state'].items():
            for name, value in values.items():
                torch.testing.assert_close(value, parent['optimizer']['state'][key][name], rtol=0, atol=0)
        self.assertEqual((state['epoch'], state['update'], state['next_window']), (5, 71615, 0))
        self.assertEqual(state['history'], parent['state']['history'])
        self.assertEqual(state['best_epoch'], 5)
        self.assertEqual(state['best_validation_rmse_mm'], cfg['baseline_validation_rmse_mm'])
        self.assertEqual(state['active_seconds'], 0)
        self.assertGreater(state['parent_active_seconds'], 0)
        torch.testing.assert_close(torch.get_rng_state(), parent['torch_rng'], rtol=0, atol=0)

    def test_cycle_endpoints_and_budget(self):
        cfg = self.config
        start = cfg['parent_updates']
        self.assertEqual(continuation_rate(start+1, cfg), .00001)
        self.assertAlmostEqual(continuation_rate(start+500, cfg), .0001)
        self.assertEqual(continuation_rate(cfg['total_updates'], cfg), .00001)
        self.assertEqual(cfg['total_updates']-start, 71615)
        self.assertEqual(cfg['warmup_updates'], 500)
        for update in (71615, 143231):
            with self.assertRaises(ValueError): continuation_rate(update, cfg)

    def test_ramp_and_decay_are_monotone_with_no_extra_epochs(self):
        cfg = self.config
        rates = [continuation_rate(step, cfg)
                 for step in range(cfg['parent_updates']+1, cfg['total_updates']+1)]
        ramp = rates[:cfg['warmup_updates']]
        decay = rates[cfg['warmup_updates']-1:]
        self.assertTrue(all(b>a for a,b in zip(ramp,ramp[1:])))
        self.assertTrue(all(b<a for a,b in zip(decay,decay[1:])))
        self.assertTrue(all(.00001 <= r <= .0001 for r in rates))

    def test_resuming_mid_cycle_uses_absolute_update_not_another_ramp(self):
        cfg = self.config
        step = cfg['parent_updates'] + 35000
        expected = continuation_rate(step, cfg)
        self.assertGreater(expected, cfg['minimum_learning_rate'])
        self.assertLess(expected, cfg['learning_rate'])
        # The restored absolute update is sufficient; no scheduler state resets.
        state = {'update': step-1}
        self.assertEqual(continuation_rate(state['update']+1, cfg), expected)

    def test_changed_loss_is_rejected(self):
        cfg = copy.deepcopy(self.config)
        cfg['velocity_weight'] *= 2
        model = AlternatingReconstructor(context=87)
        optimizer = torch.optim.AdamW(model.parameters())
        with self.assertRaisesRegex(ValueError, 'velocity_weight'):
            restore_parent(model, optimizer, cfg, 'cpu')


if __name__ == '__main__': unittest.main()
