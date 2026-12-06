"""Focused validation tests for Video Combine prefix-video inputs."""

import os
import json
import shutil
import subprocess
from fractions import Fraction
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import server

if not hasattr(server.PromptServer, 'instance'):
    server.PromptServer.instance = SimpleNamespace(prompt_queue=SimpleNamespace())

from videohelpersuite.nodes import resolve_prefix_video, compose_prefix_video, ffmpeg_path


class PrefixVideoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.first = self.root / 'first clip.mp4'
        self.last = self.root / 'last clip.MKV'
        self.first.touch()
        self.last.touch()

    def test_existing_paths_preserve_string_spelling_and_order(self):
        spaced = self.root / ' clip.mp4 '
        spaced.touch()
        first, last = str(self.first), str(self.last)
        self.assertEqual(resolve_prefix_video(first), [first])
        self.assertEqual(resolve_prefix_video([first, str(spaced), last]), [first, str(spaced), last])
        self.assertEqual(resolve_prefix_video((first, last)), [first, last])
        self.assertEqual(resolve_prefix_video(f'\n{first}\n  \n{last}\n'), [first, last])
        self.assertEqual(resolve_prefix_video(None), [])
        self.assertEqual(resolve_prefix_video(''), [])
        self.assertEqual(resolve_prefix_video((True, [])), [])

    def test_missing_relative_entry_shows_line_index_raw_path_and_resolution(self):
        missing = os.path.relpath(self.root / "missing 'clip'.mp4")
        with self.assertRaises(ValueError) as caught:
            resolve_prefix_video(f'\n{self.first}\n  \n{missing}\n')
        message = str(caught.exception)
        self.assertIn('entry 4', message)
        self.assertIn(repr(missing), message)
        self.assertIn(repr(os.getcwd()), message)
        self.assertIn(repr(os.path.abspath(missing)), message)
        self.assertIn('does not exist or is inaccessible', message)

    def test_directory_and_non_string_report_entry_without_workflow_contents(self):
        with self.assertRaises(ValueError) as caught:
            resolve_prefix_video([str(self.first), str(self.root)])
        self.assertIn('entry 2', str(caught.exception))
        self.assertIn(repr(str(self.root)), str(caught.exception))
        self.assertIn('directory', str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            resolve_prefix_video([str(self.first), {'unrelated': 'private workflow data'}])
        self.assertIn('entry 2', str(caught.exception))
        self.assertIn('expected a string path', str(caught.exception))
        self.assertNotIn('private workflow data', str(caught.exception))
        with self.assertRaisesRegex(ValueError, 'got int'):
            resolve_prefix_video(123)

    def test_vhs_validates_only_last_supported_candidate(self):
        missing_preview = str(self.root / 'unused-preview.mp4')
        metadata = str(self.root / 'unused.png')
        selected = str(self.last)
        self.assertEqual(resolve_prefix_video((True, [missing_preview, metadata, selected])), [selected])
        missing_final = str(self.root / 'missing final.mp4')
        with self.assertRaises(ValueError) as caught:
            resolve_prefix_video((False, [str(self.first), metadata, missing_final]))
        self.assertIn('VHS_FILENAMES entry 3', str(caught.exception))
        self.assertIn(repr(missing_final), str(caught.exception))
        self.assertIn('does not exist or is inaccessible', str(caught.exception))

    def test_vhs_reports_unsupported_and_selected_directory(self):
        unsupported = str(self.root / 'preview.png')
        with self.assertRaises(ValueError) as caught:
            resolve_prefix_video((True, [unsupported]))
        self.assertIn('entry 1', str(caught.exception))
        self.assertIn(repr(unsupported), str(caught.exception))
        self.assertIn('no supported video', str(caught.exception))
        directory = self.root / 'directory.mp4'
        directory.mkdir()
        with self.assertRaises(ValueError) as caught:
            resolve_prefix_video((True, [str(directory)]))
        self.assertIn(repr(str(directory)), str(caught.exception))
        self.assertIn('directory', str(caught.exception))


class PrefixVideoCompositionTests(unittest.TestCase):
    def setUp(self):
        self.probe = shutil.which('ffprobe')
        if not self.probe or not ffmpeg_path:
            self.skipTest('FFmpeg and ffprobe are required')
        encoders = subprocess.run([ffmpeg_path, '-hide_banner', '-encoders'],
                                  capture_output=True, text=True, check=True).stdout
        if 'libaom-av1' not in encoders:
            self.skipTest('libaom-av1 encoder is required')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = os.environ.copy()
        self.fmt = {'extension': 'mkv', 'main_pass': ['-c:v', 'libaom-av1', '-cpu-used', '8', '-crf', '40'],
                    'audio_pass': ['-c:a', 'libopus']}

    def make_segment(self, name, color, size='32x32', rate=5):
        path = self.root / name
        subprocess.run([ffmpeg_path, '-v', 'error', '-y', '-f', 'lavfi', '-i',
                        f'color={color}:s={size}:r={rate}:d=1', '-vf', 'setsar=1',
                        '-c:v', 'libaom-av1', '-cpu-used', '8', '-crf', '40', str(path)],
                       capture_output=True, check=True)
        return str(path)

    def frames(self, path):
        result = subprocess.run([ffmpeg_path, '-v', 'error', '-i', path, '-map', '0:v:0',
                                 '-f', 'framemd5', '-'], capture_output=True, text=True, check=True)
        return [line.rsplit(',', 1)[-1].strip() for line in result.stdout.splitlines()
                if line and not line.startswith('#')]

    def timestamps(self, path):
        result = subprocess.run([self.probe, '-v', 'error', '-select_streams', 'v:0',
                                 '-show_entries', 'packet=pts_time', '-of', 'json', path],
                                capture_output=True, check=True)
        return sorted(Fraction(p['pts_time']) for p in json.loads(result.stdout)['packets'])

    def test_repeated_av1_replacement_audio_joins_keep_frames_and_cadence(self):
        red = self.make_segment('red.mkv', 'red')
        blue = self.make_segment('blue.mkv', 'blue')
        expected = self.frames(red)
        current = red
        replacement = (['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=10'], None)
        for i in range(3):
            output = str(self.root / f'joined{i}.mkv')
            with patch('videohelpersuite.nodes.logger.info') as log:
                compose_prefix_video([current], blue, output, self.fmt, [], (32, 32), 5, self.env, replacement)
            text = ' '.join(str(call.args[0]) for call in log.call_args_list)
            self.assertIn('video stream copy', text)
            self.assertIn('probe/check', text)
            self.assertIn('replacement audio', text)
            self.assertIn('combined FFmpeg invocation', text)
            expected += self.frames(blue)
            self.assertEqual(self.frames(output), expected)
            stamps = self.timestamps(output)
            self.assertEqual(len(stamps), len(expected))
            self.assertTrue(all(abs((stamp - stamps[0]) - Fraction(n, 5)) <= Fraction(1, 1000)
                                for n, stamp in enumerate(stamps)))
            current = output

    def test_mismatch_reports_all_fields_and_reencodes(self):
        first = self.make_segment('small.mkv', 'red')
        tail = self.make_segment('large.mkv', 'blue', '48x48')
        with patch('videohelpersuite.nodes.logger.info') as log:
            compose_prefix_video([first], tail, str(self.root / 'mismatch.mkv'),
                                 self.fmt, [], (48, 48), 5, self.env)
        text = ' '.join(str(call.args[0]) for call in log.call_args_list)
        self.assertIn('video re-encode', text)
        self.assertIn('width=', text)
        self.assertIn('height=', text)
        self.assertIn(first, text)
        self.assertIn(tail, text)

    def test_rate_mismatch_preserves_replacement_audio_duration(self):
        first = self.make_segment('slow.mkv', 'red', rate=4)
        tail = self.make_segment('normal.mkv', 'blue')
        output = str(self.root / 'rate-mismatch.mkv')
        replacement = (['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=5'], None)
        with patch('videohelpersuite.nodes.logger.info') as log:
            compose_prefix_video([first], tail, output, self.fmt, [], (32, 32), 5, self.env, replacement)
        self.assertIn('video re-encode', ' '.join(str(c.args[0]) for c in log.call_args_list))
        result = subprocess.run([self.probe, '-v', 'error', '-show_streams', '-of', 'json', output],
                                capture_output=True, check=True)
        streams = json.loads(result.stdout)['streams']
        self.assertTrue(any(stream['codec_type'] == 'audio' for stream in streams))
        self.assertEqual(len(self.frames(output)), 10)
        # Decode to PCM to check that replacement audio spans the two-second video.
        pcm = subprocess.run([ffmpeg_path, '-v', 'error', '-i', output, '-map', '0:a:0',
                              '-ac', '1', '-ar', '48000', '-f', 's16le', '-'],
                             capture_output=True, check=True).stdout
        self.assertGreaterEqual(len(pcm), 48000 * 2 * 1.95)

    def test_mp4_aac_joins_start_at_zero(self):
        red = self.make_segment('red.mp4', 'red')
        blue = self.make_segment('blue.mp4', 'blue')
        fmt = dict(self.fmt, extension='mp4', audio_pass=['-c:a', 'aac'])
        replacement = (['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=10'], None)
        current = red
        for i in range(3):
            output = str(self.root / f'aac-joined{i}.mp4')
            with patch('videohelpersuite.nodes.logger.info') as log:
                compose_prefix_video([current], blue, output, fmt, [], (32, 32), 5, self.env, replacement)
            self.assertIn('video stream copy', ' '.join(str(c.args[0]) for c in log.call_args_list))
            stamps = self.timestamps(output)
            self.assertEqual(stamps[0], 0)
            self.assertEqual(len(stamps), (i + 2) * 5)
            self.assertTrue(all(abs(stamp - Fraction(n, 5)) <= Fraction(1, 1000)
                                for n, stamp in enumerate(stamps)))
            current = output

    def test_different_reported_average_requires_matching_packet_timeline(self):
        first = self.make_segment('first.mp4', 'red')
        tail = self.make_segment('tail.mp4', 'blue')
        real_run = subprocess.run

        def altered_average(args, **kwargs):
            result = real_run(args, **kwargs)
            if '-show_streams' in args and args[-1] == first:
                data = json.loads(result.stdout)
                next(stream for stream in data['streams'] if stream['codec_type'] == 'video')['avg_frame_rate'] = '499/100'
                result.stdout = json.dumps(data).encode()
            return result

        with patch('videohelpersuite.nodes.subprocess.run', side_effect=altered_average), \
             patch('videohelpersuite.nodes.logger.info') as log:
            compose_prefix_video([first], tail, str(self.root / 'average.mp4'),
                                 dict(self.fmt, extension='mp4'), [], (32, 32), 5, self.env)
        text = ' '.join(str(c.args[0]) for c in log.call_args_list)
        self.assertIn('accepted 5 packet timestamps', text)
        self.assertIn('video stream copy', text)
        self.assertIn('499/100', text)

    def test_gap_in_packet_timeline_rejects_copy_with_exact_evidence(self):
        first = str(self.root / 'gap.mp4')
        subprocess.run([ffmpeg_path, '-v', 'error', '-y', '-f', 'lavfi', '-i',
                        'color=red:s=32x32:r=5:d=1', '-vf',
                        'setsar=1,setpts=PTS+if(gte(N\\,3)\\,0.2/TB\\,0)',
                        '-fps_mode', 'vfr', '-c:v', 'libaom-av1', '-cpu-used', '8',
                        '-crf', '40', first], capture_output=True, check=True)
        tail = self.make_segment('tail.mp4', 'blue')
        with patch('videohelpersuite.nodes.logger.info') as log:
            compose_prefix_video([first], tail, str(self.root / 'gap-result.mp4'),
                                 dict(self.fmt, extension='mp4'), [], (32, 32), 5, self.env)
        text = ' '.join(str(c.args[0]) for c in log.call_args_list)
        self.assertIn('video re-encode', text)
        self.assertIn('packet 3: observed offset', text)
        self.assertIn('expected', text)
        self.assertIn(first, text)
        self.assertIn(tail, text)


if __name__ == '__main__':
    unittest.main()
