"""Regression coverage for asynchronous Video Combine reservations and ordering."""
import os
import io
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import server

if not hasattr(server.PromptServer, 'instance'):
    server.PromptServer.instance = SimpleNamespace(prompt_queue=SimpleNamespace())

from videohelpersuite.nodes import VideoCombine, _background_encoder, ffmpeg_process


class BackgroundEncodeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = self.temp.name
        self.events = []
        self.server = SimpleNamespace(client_id='client', send_sync=lambda *args: self.events.append(args))
        patches = [
            patch.object(server.PromptServer, 'instance', self.server, create=True),
            patch('videohelpersuite.nodes.folder_paths.get_output_directory', return_value=self.root),
            patch('videohelpersuite.nodes.folder_paths.get_save_image_path', return_value=(self.root, 'clip', 1, '', 'clip')),
            patch('videohelpersuite.nodes.apply_format_widgets', return_value={'extension': 'mp4', 'main_pass': []}),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def test_immediate_return_fifo_prefix_and_published_preview(self):
        started, release = threading.Event(), threading.Event()
        seen = []
        def fake_encode(**args):
            seen.append(args['prefix_video'])
            if len(seen) == 1:
                started.set()
                self.assertTrue(release.wait(10))
            else:
                self.assertTrue(os.path.isfile(args['prefix_video'][1][-1]))
            folder = args['_staging_folder']
            stem = 'clip_%05d' % args['_reserved_counter']
            names = [stem + '.webp', stem + '.mp4']
            if args['prefix_video']:
                names.append(stem + '-combined.mp4')
            files = [os.path.join(folder, name) for name in names]
            for filename in files:
                Path(filename).touch()
            return {'result': ((True, files),), 'ui': {'gifs': [{'filename': names[-1]}]}}
        node = VideoCombine()
        with patch.object(node, '_combine_video', side_effect=fake_encode):
            first = node.combine_video(8, 0, images=[object()], format='video/h264-mp4', background_encode=True)
            self.assertTrue(started.wait(10))
            first_files = first['result'][0]
            self.assertFalse(os.path.exists(first_files[1][-1]))
            second = node.combine_video(8, 0, images=[object()], format='video/h264-mp4', background_encode=True, prefix_video=first_files)
            self.assertEqual(Path(second['result'][0][1][-1]).name, 'clip_00002-combined.mp4')
            release.set()
            _background_encoder.submit(lambda: None).result(timeout=10)
        self.assertTrue(os.path.isfile(second['result'][0][1][-1]))
        self.assertEqual(len(self.events), 2)
        self.assertEqual(self.events[-1][1]['preview']['fullpath'], second['result'][0][1][-1])
        self.assertEqual(self.events[-1][2], 'client')

    def test_default_sync_reserves_a_distinct_number_and_failure_is_reported(self):
        started, release = threading.Event(), threading.Event()
        node = VideoCombine()
        def fail(**args):
            started.set()
            self.assertTrue(release.wait(10))
            raise RuntimeError('encode broke')
        with patch.object(node, '_combine_video', side_effect=fail):
            node.combine_video(8, 0, images=[object()], format='video/h264-mp4', background_encode=True)
            self.assertTrue(started.wait(10))
        with patch.object(node, '_combine_video', return_value={'result': ((True, []),)}) as sync:
            node.combine_video(8, 0, images=[object()])
            self.assertEqual(sync.call_args.kwargs['_reserved_counter'], 2)
        release.set()
        _background_encoder.submit(lambda: None).result(timeout=10)
        self.assertEqual(self.events[-1][1]['error'], 'encode broke')
        self.assertFalse(list(Path(self.root).glob('*.vhs-reserved')))

    def test_unsupported_modes_are_rejected(self):
        node = VideoCombine()
        with self.assertRaisesRegex(ValueError, 'meta batches'):
            node.combine_video(8, 0, images=[object()], format='video/h264-mp4', background_encode=True, meta_batch=object())
        with self.assertRaisesRegex(ValueError, 'container'):
            node.combine_video(8, 0, images=[object()], format='image/gif', background_encode=True)

    def test_ffmpeg_nonzero_exit_is_reported_for_background(self):
        class FailedProcess:
            def __enter__(self):
                self.stdin = io.BytesIO()
                self.stderr = io.BytesIO(b'codec failed')
                return self
            def __exit__(self, *args):
                self.returncode = 1
        with patch('videohelpersuite.nodes.subprocess.Popen', return_value=FailedProcess()):
            process = ffmpeg_process(['ffmpeg'], {}, {}, 'output.mp4', {}, fail_on_error=True)
            process.send(None)
            process.send(b'frame')
            with self.assertRaisesRegex(RuntimeError, 'status 1.*codec failed'):
                process.send(None)
