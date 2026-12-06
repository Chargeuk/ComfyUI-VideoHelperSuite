"""Focused validation tests for Video Combine prefix-video inputs."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import server

if not hasattr(server.PromptServer, 'instance'):
    server.PromptServer.instance = SimpleNamespace(prompt_queue=SimpleNamespace())

from videohelpersuite.nodes import resolve_prefix_video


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


if __name__ == '__main__':
    unittest.main()
