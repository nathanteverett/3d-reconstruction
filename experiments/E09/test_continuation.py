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

    def test_terminal_rate_does_not_restart_or_extend_the_old_cosine(self):
        for update in (71616, 90000, 143230):
            self.assertEqual(continuation_rate(update, self.config), .00001)
        for update in (71615, 143231):
            with self.assertRaises(ValueError): continuation_rate(update, self.config)

    def test_changed_loss_is_rejected(self):
        cfg = copy.deepcopy(self.config)
        cfg['velocity_weight'] *= 2
        model = AlternatingReconstructor(context=87)
        optimizer = torch.optim.AdamW(model.parameters())
        with self.assertRaisesRegex(ValueError, 'velocity_weight'):
            restore_parent(model, optimizer, cfg, 'cpu')


if __name__ == '__main__': unittest.main()
