"""Regression coverage for Load Video source identity and image dimensions."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import server

if not hasattr(server.PromptServer, 'instance'):
    server.PromptServer.instance = SimpleNamespace(prompt_queue=SimpleNamespace())

from videohelpersuite import load_video_nodes as loaders
from videohelpersuite.nodes import VideoInfo, VideoInfoSource, VideoInfoLoaded


def fake_frames(**kwargs):
    yield (1920, 1080, 24, 1, 24, 1 / 24, 1, 2, 2, False)
    yield np.zeros((2, 2, 3), dtype=np.float32)
    yield np.zeros((2, 2, 3), dtype=np.float32)


class VideoInfoMetadataTests(unittest.TestCase):
    def setUp(self):
        self.original_load_video = loaders.load_video
        def load_with_fake_frames(*args, **kwargs):
            kwargs['generator'] = fake_frames
            return self.original_load_video(*args, **kwargs)
        patches = [
            patch.object(loaders, 'load_video', side_effect=load_with_fake_frames),
            patch.object(loaders, 'validate_path', return_value=True),
            patch.object(loaders, 'lazy_get_audio', return_value=None),
            patch.object(loaders.folder_paths, 'get_annotated_filepath',
                  side_effect=lambda name: '/input/' + name),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def call_loader(self, cls, video, **extra):
        return cls().load_video(video=video, frame_load_cap=0, skip_first_frames=0,
                                select_every_nth=1, **extra)[3]

    def test_four_entry_points_populate_identity_and_megapixels(self):
        for cls in (loaders.LoadVideoUpload, loaders.LoadVideoFFmpegUpload,
                    loaders.LoadVideoPath, loaders.LoadVideoFFmpegPath):
            with self.subTest(node=cls.__name__):
                upload = cls in (loaders.LoadVideoUpload, loaders.LoadVideoFFmpegUpload)
                original = 'my.clip.final.mp4' if upload else '/videos/my.clip.final.mp4'
                info = self.call_loader(cls, original)
                self.assertEqual(info['video_path'], '/input/' + original if upload else original)
                self.assertEqual(info['video_name'], 'my.clip.final')
                self.assertEqual(info['video_full_name'], 'my.clip.final.mp4')
                self.assertEqual(info['source_megapixels'], 2.0736)
                self.assertEqual(info['loaded_megapixels'], 0.000004)

    def test_path_url_names_and_download_fallback(self):
        for cls in (loaders.LoadVideoPath, loaders.LoadVideoFFmpegPath):
            for url, downloaded, expected in (
                ('https://example.test/vid/my%20clip.v1.mp4?token=x#fragment', '/tmp/other.mp4', 'my clip.v1.mp4'),
                ('https://example.test/watch?id=3', '/tmp/downloaded.final.webm', 'downloaded.final.webm'),
                ('https://example.test/watch?id=3', None, 'watch'),
                ('https://example.test/', '/tmp/download.mp4', 'download.mp4'),
            ):
                with self.subTest(node=cls.__name__, url=url, download=downloaded):
                    with patch.object(loaders, 'try_download_video', return_value=downloaded):
                        info = self.call_loader(cls, url)
                    self.assertEqual(info['video_path'], url)
                    self.assertEqual(info['video_full_name'], expected)
                    self.assertEqual(info['video_name'], expected.rsplit('.', 1)[0] if '.' in expected else expected)

    def test_reader_socket_order_values_and_legacy_fallback(self):
        info = self.call_loader(loaders.LoadVideoPath, '/videos/my.clip.mp4')
        all_reader, src_reader, dst_reader = VideoInfo(), VideoInfoSource(), VideoInfoLoaded()
        identity = ('/videos/my.clip.mp4', 'my.clip', 'my.clip.mp4')
        self.assertEqual(VideoInfo.RETURN_NAMES[-5:], ('video_path', 'video_name', 'video_full_name', 'source_megapixels', 'loaded_megapixels'))
        self.assertEqual(VideoInfo.RETURN_TYPES[-5:], ('STRING', 'STRING', 'STRING', 'FLOAT', 'FLOAT'))
        self.assertEqual(VideoInfoSource.RETURN_NAMES[-4:], ('video_path', 'video_name', 'video_full_name', 'source_megapixels'))
        self.assertEqual(VideoInfoSource.RETURN_TYPES[-4:], ('STRING', 'STRING', 'STRING', 'FLOAT'))
        self.assertEqual(VideoInfoLoaded.RETURN_NAMES[-1:], ('loaded_megapixels',))
        self.assertEqual(VideoInfoLoaded.RETURN_TYPES[-1:], ('FLOAT',))
        self.assertEqual(all_reader.get_video_info(info)[-5:], (*identity, 2.0736, 0.000004))
        self.assertEqual(src_reader.get_video_info(info)[-4:], (*identity, 2.0736))
        self.assertEqual(dst_reader.get_video_info(info)[-1:], (0.000004,))
        old = {k: v for k, v in info.items() if k not in ('video_path', 'video_name', 'video_full_name', 'source_megapixels', 'loaded_megapixels')}
        self.assertEqual(all_reader.get_video_info(old)[-5:], ('', '', '', 2.0736, 0.000004))
        self.assertEqual(src_reader.get_video_info(old)[-4:], ('', '', '', 2.0736))
        self.assertEqual(dst_reader.get_video_info(old)[-1:], (0.000004,))

    def test_disk_image_route_preserves_info(self):
        with patch.object(loaders, '_save_loaded_frames_to_disk', return_value='disk image'):
            result = loaders.LoadVideoUpload().load_video(video='a.multi.mp4', frame_load_cap=0,
                       skip_first_frames=0, select_every_nth=1, vts_return_type='DiskImage')
        self.assertEqual(result[0], 'disk image')
        self.assertEqual(result[3]['video_name'], 'a.multi')
        self.assertEqual(result[3]['loaded_megapixels'], 0.000004)

    def test_meta_batch_and_latent_keep_image_space_dimensions(self):
        batch = SimpleNamespace(inputs={}, total_frames=100, frames_per_batch=1)
        for _ in range(2):
            info = self.call_loader(loaders.LoadVideoPath, '/videos/a.mp4', meta_batch=batch, unique_id='node')
            self.assertEqual((info['source_megapixels'], info['loaded_megapixels']), (2.0736, 0.000004))
            self.assertEqual(info['video_name'], 'a')
        class FakeVAE:
            downscale_ratio = 1
            latent_channels = 4
            def encode(self, images):
                return torch.zeros((len(images), 4, 2, 2))
        for cls in (loaders.LoadVideoUpload, loaders.LoadVideoPath, loaders.LoadVideoFFmpegPath):
            with self.subTest(node=cls.__name__):
                info = self.call_loader(cls, 'a.mp4', vae=FakeVAE())
                self.assertEqual(info['loaded_megapixels'], 0.000004)
