"""Checks for the demo app's Python side: motion file, probe, model seam, pipeline, MCP tools, bridge."""
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from motion_tool import bridge, library, lifting, motion_file, pipeline, probe  # noqa: E402
from motion_tool.frontend import FrontendResult  # noqa: E402
from motion_tool.mcp_server import MotionTools  # noqa: E402
from motion_tool.skeleton import EDGES, JOINTS  # noqa: E402


def sample_doc(frames=5, joints=JOINTS, edges=EDGES, positions=None, with_2d=True):
    t = np.arange(frames) / 30.0
    if positions is None:
        rng = np.random.default_rng(0)
        positions = rng.normal(scale=0.3, size=(frames, len(joints), 3))
    image = np.full((frames, len(joints), 2), 100.0) if with_2d else None
    return motion_file.build(t=t, joints=joints, edges=edges, clip={'frame_count': frames},
                             producer={'tool': 'test'}, positions=positions, image_2d=image)


class MotionFileTests(unittest.TestCase):
    def test_round_trip_keeps_tenth_of_a_millimetre(self):
        positions = np.zeros((3, len(JOINTS), 3))
        positions[0, 0] = [0.12345678, -0.00004, 1.99996]
        doc = sample_doc(frames=3, positions=positions)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'motion.json'
            motion_file.write(path, doc)
            back = motion_file.read(path)
            self.assertEqual(json.loads(path.read_text()), doc)
        np.testing.assert_allclose(back.positions[0, 0], [0.1235, 0.0, 2.0])
        self.assertEqual(doc['position']['head'][0], [0.1235, 0.0, 2.0])
        self.assertNotIn('-0.0', motion_file.dumps(doc))

    def test_unavailable_frames_are_null_and_keep_timestamps(self):
        positions = np.ones((4, len(JOINTS), 3))
        positions[2, 3, 1] = np.nan
        doc = sample_doc(frames=4, positions=positions)
        self.assertIsNone(doc['position'][JOINTS[3]][2])
        self.assertEqual(len(doc['t']), 4)
        motion = motion_file.from_doc(doc)
        self.assertTrue(np.isnan(motion.positions[2, 3]).all())
        self.assertEqual(motion.header()['availability']['per_joint_3d_frames'][JOINTS[3]], 3)

    def test_axis_conversion_is_a_rotation_about_x(self):
        native = np.array([[0.1, 0.2, 0.3]])
        np.testing.assert_allclose(motion_file.native_to_file_axes(native), [[0.1, -0.2, -0.3]])
        basis = motion_file.native_to_file_axes(np.eye(3))
        self.assertAlmostEqual(np.linalg.det(basis), 1.0)

    def test_second_skeleton_uses_its_own_edges(self):
        joints = ['pelvis', 'neck', 'nose', 'left_hand', 'right_hand']
        edges = [['pelvis', 'neck'], ['neck', 'nose'], ['neck', 'left_hand'], ['neck', 'right_hand']]
        doc = sample_doc(frames=2, joints=joints, edges=edges, with_2d=False)
        motion = motion_file.from_doc(doc)
        self.assertEqual(motion.doc['skeleton']['edges'], edges)
        names, frames = motion.select(['nose'])
        self.assertEqual(names, ['nose'])
        with self.assertRaises(KeyError):
            motion.select(['head'])

    def test_validation_rejects_bad_edges_and_time(self):
        doc = sample_doc()
        doc['skeleton']['edges'].append(['head', 'tail'])
        with self.assertRaisesRegex(ValueError, 'tail'):
            motion_file.validate(doc)
        doc = sample_doc()
        doc['t'][2] = doc['t'][1]
        with self.assertRaisesRegex(ValueError, 'increase'):
            motion_file.validate(doc)

    def test_frame_lookup_and_interval_selection(self):
        motion = motion_file.from_doc(sample_doc(frames=10))
        self.assertEqual(motion.frame_at(0.049), 1)
        self.assertEqual(motion.frame_at(-5), 0)
        self.assertEqual(motion.frame_at(99), 9)
        _, frames = motion.select(start_s=0.1, end_s=0.2, every=2)
        np.testing.assert_array_equal(frames, [3, 5])


class ProbeTests(unittest.TestCase):
    def test_rejects_missing_and_unsupported_extensions(self):
        self.assertEqual(probe.probe('/no/such/file.mp4')['reason'], 'missing')
        with tempfile.NamedTemporaryFile(suffix='.avi') as handle:
            result = probe.probe(handle.name)
        self.assertEqual(result['reason'], 'extension')
        self.assertIn('MP4 or MOV', result['message'])

    def test_rejects_unsupported_codec_with_its_name(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'clip.mp4'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 48))
            for _ in range(40):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.release()
            result = probe.probe(path)
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'codec')
        self.assertIn('MPEG-4 Part 2', result['message'])

    def test_codec_names(self):
        self.assertEqual(probe.describe_codec('hvc1'), 'HEVC')
        self.assertEqual(probe.describe_codec('avc1'), 'H.264')
        self.assertEqual(probe.describe_codec('apcn'), 'ProRes')


class LifterTests(unittest.TestCase):
    def data(self, frames=6):
        xy = np.tile(np.linspace(100, 700, len(JOINTS))[None, :, None], (frames, 1, 2)).astype(np.float32)
        return lifting.LiftInput(inputs=np.zeros((frames, len(JOINTS), 3), np.float32), xy=xy,
                                 scores=np.ones((frames, len(JOINTS)), np.float32),
                                 timestamps=np.arange(frames) / 30, fps=30.0, image_size=(1080, 1920))

    def test_default_model_is_e11_without_user_configuration(self):
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch('motion_tool.lifting.read_settings', return_value={}), \
                mock.patch('motion_tool.e11.create') as create:
            os.environ.pop('MOTION_STUDY_LIFTER', None)
            lifter = lifting.load_lifter()
            self.assertIs(lifter, create.return_value)
            create.assert_called_once_with()

    def test_explicit_developer_none_mode_remains_available(self):
        lifter = lifting.load_lifter('none')
        self.assertEqual(lifter.name, 'none')
        self.assertIsNone(lifting.run_lifter(lifter, self.data()))

    def test_plugin_is_loaded_from_module_spec_and_contract_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'fake_lifter_mod.py').write_text(
                'import numpy as np\n'
                'class L:\n'
                '    name="fake"; label="Fake"; is_reconstruction=True\n'
                '    def __init__(self, bad=False): self.bad=bad\n'
                '    def describe(self): return {"v": 1}\n'
                '    def lift(self, data, progress=None):\n'
                '        n=len(data.timestamps)\n'
                '        return np.zeros((n-1 if self.bad else n, 13, 3))\n'
                'def good(): return L()\n'
                'def bad(): return L(True)\n')
            sys.path.insert(0, tmp)
            try:
                good = lifting.load_lifter('fake_lifter_mod:good')
                self.assertEqual(lifting.run_lifter(good, self.data()).shape, (6, 13, 3))
                with self.assertRaisesRegex(ValueError, 'shape'):
                    lifting.run_lifter(lifting.load_lifter('fake_lifter_mod:bad'), self.data())
            finally:
                sys.path.remove(tmp)
                sys.modules.pop('fake_lifter_mod', None)
        with self.assertRaisesRegex(ValueError, 'Unknown model'):
            lifting.load_lifter('nonsense')

    def test_debug_lifter_is_flat_and_labelled(self):
        lifter = lifting.load_lifter('debug-flat')
        out = lifting.run_lifter(lifter, self.data())
        self.assertFalse(lifter.is_reconstruction)
        np.testing.assert_array_equal(out[..., 2], 0)


def fake_frontend(frames=40, missing=()):
    xy = np.tile(np.linspace(200, 900, len(JOINTS))[None, :, None], (frames, 1, 2)).astype(np.float32)
    xy[list(missing)] = np.nan
    return FrontendResult(inputs=np.zeros((frames, len(JOINTS), 3), np.float32), xy13=xy,
                          score13=np.ones((frames, len(JOINTS)), np.float32), timestamps=np.arange(frames) / 30,
                          fps=30.0, image_size=(1080, 1920), timestamp_source='test',
                          missing_person_frames=len(missing))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.video = self.root / 'jump.mov'
        self.video.write_bytes(b'not really a video')
        self.patches = [
            mock.patch.object(pipeline, 'probe', return_value={'ok': True, 'codec': 'HEVC'}),
            mock.patch.object(pipeline, '_thumbnail'),
            mock.patch.object(pipeline.frontend, 'pick_device', return_value='cpu'),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def run_pipeline(self, lifter='none', frontend_result=None):
        events = []

        def extract(video, device, progress, preview_every=1):
            progress(frame=40, total=40, preview=[[0.5, 0.5]] * 13, image_size=[1080, 1920])
            return frontend_result or fake_frontend()

        with mock.patch.object(pipeline.frontend, 'extract', side_effect=extract) as extract_mock:
            summary = pipeline.run(self.video, library=self.root / 'lib', lifter_spec=lifter, emit=events.append)
        return summary, events, extract_mock

    def test_empty_seam_writes_2d_only_file_and_reuses_cache(self):
        summary, events, extract = self.run_pipeline()
        self.assertFalse(summary['has_3d'])
        self.assertEqual(events[-1]['event'], 'done')
        self.assertIn('progress', [e['event'] for e in events])
        motion = library.load_motion(summary['id'], self.root / 'lib')
        self.assertFalse(motion.has_3d)
        self.assertTrue(motion.has_2d)
        self.assertTrue(any('No 3D model' in line for line in motion.doc['limits']))
        extract.assert_called_once()
        summary2, events2, extract2 = self.run_pipeline(lifter='debug-flat')
        extract2.assert_not_called()
        self.assertTrue(summary2['has_3d'])
        self.assertIn('skipped', [e.get('state') for e in events2 if e.get('stage') == 'detecting_2d'])

    def test_video_without_a_person_is_an_engine_error(self):
        with self.assertRaises(pipeline.EngineError) as caught:
            self.run_pipeline(frontend_result=fake_frontend(frames=30, missing=range(30)))
        self.assertEqual(caught.exception.code, 'no_person')


class BridgeServer:
    def __init__(self, token):
        received = self.received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.headers.get('X-Motion-Token') != token:
                    self.send_response(403)
                    self.end_headers()
                    return
                received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

            def log_message(self, *args):
                pass

        self.server = HTTPServer(('127.0.0.1', 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class McpToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {'MOTION_STUDY_HOME': str(self.home)})
        self.env.start()
        folder = self.home / 'library' / 'abcdef0123456789'
        folder.mkdir(parents=True)
        positions = np.tile(np.arange(30, dtype=float)[:, None, None] / 1000, (1, len(JOINTS), 3))
        positions[5, JOINTS.index('right_elbow')] = np.nan
        motion_file.write(folder / 'motion.json', sample_doc(frames=30, positions=positions))
        (folder / 'clip.json').write_text(json.dumps({
            'id': 'abcdef0123456789', 'title': 'IMG_7001', 'source_name': 'IMG_7001.MOV', 'duration_s': 0.97,
            'frame_count': 30, 'fps': 30.0, 'has_3d': True, 'created': '2026-12-03T00:00:00+00:00',
            'model': {'name': 'test', 'label': 'Test', 'is_reconstruction': True}}))
        self.tools = MotionTools(max_rows=10)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_list_and_describe(self):
        self.assertIn('IMG_7001', self.tools.list_motions())
        described = json.loads(self.tools.describe_motion('img_7001'))
        self.assertEqual(described['clip_id'], 'abcdef0123456789')
        self.assertNotIn('position', described)
        self.assertEqual(described['coords']['y'], 'up')

    def test_positions_table_blanks_and_truncation(self):
        table = self.tools.get_positions('abcdef01', joints=['right_elbow'], end_s=0.2).splitlines()
        self.assertEqual(table[0], 't,right_elbow.x,right_elbow.y,right_elbow.z')
        self.assertEqual(table[6], '0.1667,,,')
        self.assertEqual(table[2], '0.0333,0.0010,0.0010,0.0010')
        long = self.tools.get_positions('IMG_7001')
        self.assertTrue(long.startswith('# Showing the first 10 of 30 rows'))
        with_2d = self.tools.get_positions('IMG_7001', joints=['head'], end_s=0, include_2d=True)
        self.assertIn('head.u_px', with_2d)
        with self.assertRaises(LookupError):
            self.tools.get_positions('nope')

    def test_show_moment_without_app_still_answers(self):
        message = self.tools.show_moment('IMG_7001', 0.51)
        self.assertIn('not running', message)
        self.assertIn('t=0.5000', message)

    def test_show_moment_reaches_app_with_token(self):
        server = BridgeServer('secret')
        try:
            (self.home / 'bridge.json').write_text(json.dumps({'port': server.port, 'token': 'secret',
                                                               'pid': os.getpid()}))
            message = self.tools.show_moment('IMG_7001', 0.51, joints=['right_elbow'], note='Most bent')
            self.assertIn('in the app', message)
            self.assertEqual(server.received[0]['clip_id'], 'abcdef0123456789')
            self.assertAlmostEqual(server.received[0]['t'], 0.5)
            (self.home / 'bridge.json').write_text(json.dumps({'port': server.port, 'token': 'wrong'}))
            with self.assertRaises(bridge.BridgeUnavailable):
                bridge.show_moment('abcdef0123456789', 0.5)
        finally:
            server.close()

    def test_desktop_installers_preserve_local_paths(self):
        import base64
        import shlex
        from urllib.parse import parse_qs, urlparse
        from zipfile import ZipFile
        from motion_tool.agent_setup import open_installer, setup_details

        server = {'command': "/opt/User's Python/bin/python", 'args': ['-m', 'motion_tool', 'mcp'],
                  'env': {'MOTION_STUDY_HOME': '/Users/Test/Motion Études'}}
        details = setup_details(server)
        for client in ('claude_code', 'codex'):
            args = shlex.split(details[client])
            self.assertIn('MOTION_STUDY_HOME=/Users/Test/Motion Études', args)
            self.assertEqual(args[args.index('--') + 1:], [server['command'], *server['args']])

        with mock.patch('motion_tool.agent_setup.subprocess.run') as launch:
            launch.return_value.returncode = 0
            open_installer('cursor', server)
            link = urlparse(launch.call_args.args[0][-1])
            self.assertEqual(link.scheme, 'cursor')
            config = parse_qs(link.query)['config'][0]
            self.assertEqual(json.loads(base64.b64decode(config)), server)

            open_installer('claude-desktop', server)
            with ZipFile(launch.call_args.args[0][-1]) as bundle:
                manifest = json.loads(bundle.read('manifest.json'))
                self.assertEqual(manifest['server']['mcp_config']['env'], server['env'])
                launcher = bundle.read(manifest['server']['entry_point']).decode()
                self.assertEqual(shlex.split(launcher), ['exec', server['command'], *server['args']])

    def test_mcp_server_registers_tools(self):
        from motion_tool.mcp_server import build_server

        server = build_server()
        self.assertIn('Motion Study', server.instructions)


if __name__ == '__main__':
    unittest.main()


class SetupCommandTests(unittest.TestCase):
    """`motion setup`: records this Python for the app and asks before downloading the 2D models."""

    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        self.env = mock.patch.dict(os.environ, {'MOTION_STUDY_HOME': str(self.home)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def run_setup(self, *argv, cached=False, tty=True, answers=()):
        from motion_tool import cli
        replies = iter(answers)
        with mock.patch('motion_tool.frontend.weights_cached', return_value={'a': cached, 'b': cached}), \
                mock.patch('motion_tool.frontend.download_weights') as download, \
                mock.patch('motion_tool.e11.resolve_checkpoint',
                           side_effect=lambda **kwargs: Path(kwargs['settings'].get('checkpoint') or self.home / 'bundled-e11.pt')), \
                mock.patch('motion_tool.e11.verify_checkpoint'), \
                mock.patch('motion_tool.e11.E11Lifter'), \
                mock.patch.object(cli.sys.stdin, 'isatty', return_value=tty), \
                mock.patch('builtins.input', side_effect=lambda prompt='': next(replies)), \
                mock.patch('sys.stdout', new_callable=lambda: __import__('io').StringIO()):
            code = cli.main(['setup', *argv])
        return code, download, json.loads((self.home / 'settings.json').read_text())

    def test_records_this_python_and_keeps_the_model_seam(self):
        code, download, settings = self.run_setup('--model', 'my_lifter:create', cached=True)
        self.assertEqual(code, 0)
        download.assert_not_called()
        self.assertEqual(settings['python'], sys.executable)
        self.assertEqual(settings['lifter'], 'my_lifter:create')
        self.assertEqual(settings['device'], 'auto')

    def test_new_install_selects_e11_and_finds_checkpoint_without_model_options(self):
        code, download, settings = self.run_setup('--yes', cached=True)
        self.assertEqual(code, 0)
        self.assertEqual(settings['lifter'], 'motion_tool.e11:create')
        self.assertEqual(settings['checkpoint'], str((self.home / 'bundled-e11.pt').resolve()))
        download.assert_not_called()

    def test_reinstall_upgrades_old_empty_demo(self):
        (self.home / 'settings.json').write_text(json.dumps({'lifter': 'none'}))
        code, _, settings = self.run_setup('--yes', cached=True)
        self.assertEqual(code, 0)
        self.assertEqual(settings['lifter'], 'motion_tool.e11:create')

    def test_reinstall_replaces_old_default_checkpoint_and_keeps_agent_settings(self):
        (self.home / 'settings.json').write_text(json.dumps({
            'lifter': 'motion_tool.e08:create', 'checkpoint': '/old/e08.pt',
            'lifter_path': '/old/experiment', 'agent_setting': 'preserve-me'}))
        code, download, settings = self.run_setup(cached=True)
        self.assertEqual(code, 0)
        self.assertEqual(settings['lifter'], 'motion_tool.e11:create')
        self.assertEqual(settings['checkpoint'], str((self.home / 'bundled-e11.pt').resolve()))
        self.assertEqual(settings['lifter_path'], '')
        self.assertEqual(settings['agent_setting'], 'preserve-me')
        download.assert_not_called()

    def test_asks_until_yes_then_downloads(self):
        code, download, _ = self.run_setup(answers=['maybe', 'y'])
        self.assertEqual(code, 0)
        download.assert_called_once()

    def test_checkpoint_path_is_persisted_preserved_and_can_be_cleared(self):
        checkpoint = self.home / 'local model.pt'
        checkpoint.write_bytes(b'local checkpoint fixture')
        _, _, settings = self.run_setup('--model', 'custom_lifter:create',
                                        '--checkpoint', str(checkpoint), cached=True)
        self.assertEqual(settings['checkpoint'], str(checkpoint.resolve()))
        _, _, settings = self.run_setup(cached=True)
        self.assertEqual(settings['checkpoint'], str(checkpoint.resolve()))
        _, _, settings = self.run_setup('--checkpoint', '', cached=True)
        self.assertEqual(settings['checkpoint'], '')

    def test_no_skips_the_download(self):
        code, download, settings = self.run_setup(answers=['n'])
        self.assertEqual(code, 1)
        download.assert_not_called()
        self.assertEqual(settings['lifter'], 'motion_tool.e11:create')

    def test_without_a_terminal_only_yes_downloads(self):
        code, download, _ = self.run_setup(tty=False)
        self.assertEqual(code, 1)
        download.assert_not_called()
        code, download, _ = self.run_setup('--yes', tty=False)
        self.assertEqual(code, 0)
        download.assert_called_once()


@unittest.skipUnless((ROOT / 'experiments/E02/runs/ba9b8d61/best.pt').is_file(), 'local E02 checkpoint not present')
class E02LifterTests(unittest.TestCase):
    """The local E02 checkpoint through the model seam (skipped where the checkpoint isn't present)."""

    def test_windows_cover_detected_frames_only(self):
        from motion_tool.e02 import E02Lifter
        lifter = E02Lifter(device='cpu')
        self.assertTrue(lifter.is_reconstruction)
        frames = 70
        rng = np.random.default_rng(1)
        inputs = np.concatenate([rng.uniform(-0.3, 0.3, (frames, 13, 2)), np.full((frames, 13, 1), 0.9)], axis=-1)
        inputs[30] = np.nan  # a missing detection splits the clip into 30 and 39 frames
        data = lifting.LiftInput(inputs=inputs, xy=np.zeros((frames, 13, 2)), scores=np.zeros((frames, 13)),
                                 timestamps=np.arange(frames) / 30.0, fps=30.0, image_size=(1920, 1080))
        out = lifting.run_lifter(lifter, data)
        available = np.isfinite(out).all(axis=(1, 2))
        self.assertFalse(available[30])
        self.assertTrue(available[:30].all() and available[31:].all())
