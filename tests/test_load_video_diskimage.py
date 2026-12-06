import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import server

if not hasattr(server.PromptServer, "instance"):
    server.PromptServer.instance = SimpleNamespace(
        prompt_queue=SimpleNamespace()
    )

from videohelpersuite import load_video_nodes as module


class FakeDiskImage:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.shape = kwargs["image"].shape
        self.dtype = kwargs["image"].dtype
        self.ndim = kwargs["image"].ndim


class FakeMetaBatch:
    def __init__(self):
        self.inputs = {}


class LoadVideoDiskImageTests(unittest.TestCase):
    def setUp(self):
        self.save_calls = []

    def fake_save_images(self, **kwargs):
        self.save_calls.append(kwargs)
        return [
            f"{kwargs['prefix']}_{kwargs['start_sequence'] + index:06d}.{kwargs['format']}"
            for index in range(len(kwargs["image"]))
        ]

    @staticmethod
    def fake_resolve_output_identity(prefix, start_sequence):
        return prefix, start_sequence

    def support_patch(self):
        return mock.patch.object(
            module,
            "_get_vts_disk_image_support",
            return_value=(
                FakeDiskImage,
                self.fake_resolve_output_identity,
                self.fake_save_images,
            ),
        )

    def test_upload_schema_has_vts_defaults_and_unambiguous_animation_format(self):
        with mock.patch.object(
            module.folder_paths,
            "get_input_directory",
            return_value="/input",
        ), mock.patch.object(module.os, "listdir", return_value=[]):
            inputs = module.LoadVideoUpload.INPUT_TYPES()

        optional = inputs["optional"]
        self.assertEqual(optional["vts_num_workers"][1]["default"], 16)
        self.assertEqual(optional["vts_compression_level"][1]["default"], 9)
        self.assertEqual(optional["vts_quality"][1]["default"], 95)
        self.assertEqual(optional["vts_start_sequence"][1]["default"], 0)
        for name in (
            "vts_start_sequence",
            "vts_num_workers",
            "vts_compression_level",
            "vts_quality",
        ):
            self.assertEqual(optional[name][1]["step"], 1)
            self.assertNotIn(name, inputs["required"])
        self.assertIn("anim_format", optional)
        self.assertNotIn("format", optional)

    def test_legacy_upload_call_can_omit_all_vts_fields(self):
        images = torch.rand(2, 8, 8, 3)
        original = (images, 2, object(), {"loaded_frame_count": 2})
        node = module.LoadVideoUpload()

        with mock.patch.object(
            module.folder_paths,
            "get_annotated_filepath",
            return_value="/input/selected.mp4",
        ), mock.patch.object(
            module,
            "load_video",
            return_value=original,
        ) as load_mock:
            result = node.load_video(video="selected.mp4")

        self.assertIs(result, original)
        self.assertEqual(load_mock.call_args.kwargs["video"], "/input/selected.mp4")

    def test_tensor_mode_preserves_original_result_without_loading_vts(self):
        images = torch.rand(2, 8, 8, 3)
        original = (images, 2, object(), {"loaded_frame_count": 2})
        node = module.LoadVideoUpload()

        with mock.patch.object(
            module.folder_paths,
            "get_annotated_filepath",
            return_value="/input/selected.mp4",
        ), mock.patch.object(
            module,
            "load_video",
            return_value=original,
        ) as load_mock, mock.patch.object(
            module,
            "_get_vts_disk_image_support",
        ) as support_mock:
            result = node.load_video(
                video="selected.mp4",
                force_rate=0,
                custom_width=0,
                custom_height=0,
                frame_load_cap=2,
                skip_first_frames=4,
                select_every_nth=3,
                vts_return_type="Tensor",
            )

        self.assertIs(result, original)
        support_mock.assert_not_called()
        load_kwargs = load_mock.call_args.kwargs
        self.assertEqual(load_kwargs["skip_first_frames"], 4)
        self.assertEqual(load_kwargs["select_every_nth"], 3)
        self.assertNotIn("vts_return_type", load_kwargs)

    def test_animation_format_is_forwarded_under_the_legacy_backend_name(self):
        images = torch.rand(2, 8, 8, 3)
        original = (images, 2, object(), {"loaded_frame_count": 2})
        node = module.LoadVideoUpload()

        with mock.patch.object(
            module.folder_paths,
            "get_annotated_filepath",
            return_value="/input/selected.mp4",
        ), mock.patch.object(
            module,
            "load_video",
            return_value=original,
        ) as load_mock:
            result = node.load_video(
                video="selected.mp4",
                anim_format="Wan",
                vts_return_type="Tensor",
            )

        self.assertIs(result, original)
        self.assertEqual(load_mock.call_args.kwargs["format"], "Wan")
        self.assertNotIn("anim_format", load_mock.call_args.kwargs)

    def test_legacy_format_keyword_remains_supported(self):
        images = torch.rand(2, 8, 8, 3)
        original = (images, 2, object(), {"loaded_frame_count": 2})
        node = module.LoadVideoUpload()

        with mock.patch.object(
            module.folder_paths,
            "get_annotated_filepath",
            return_value="/input/selected.mp4",
        ), mock.patch.object(
            module,
            "load_video",
            return_value=original,
        ) as load_mock:
            result = node.load_video(
                video="selected.mp4",
                format="LTXV",
                vts_return_type="Tensor",
            )

        self.assertIs(result, original)
        self.assertEqual(load_mock.call_args.kwargs["format"], "LTXV")

    def test_diskimage_saves_only_the_selected_result_frames(self):
        selected_frames = torch.rand(3, 8, 8, 3)
        original = (
            selected_frames,
            3,
            object(),
            {"source_frame_count": 90, "loaded_frame_count": 3},
        )
        node = module.LoadVideoUpload()

        with mock.patch.object(
            module.folder_paths,
            "get_annotated_filepath",
            return_value="/input/selected.mp4",
        ), mock.patch.object(
            module,
            "load_video",
            return_value=original,
        ), self.support_patch():
            result = node.load_video(
                video="selected.mp4",
                force_rate=0,
                custom_width=0,
                custom_height=0,
                frame_load_cap=3,
                skip_first_frames=10,
                select_every_nth=5,
                vts_return_type="DiskImage",
                vts_prefix="selected",
                vts_start_sequence=7,
                vts_output_dir="/output",
                vts_format="png",
                vts_num_workers=2,
                vts_compression_level=6,
                vts_quality=101,
            )

        self.assertIsInstance(result[0], FakeDiskImage)
        self.assertEqual(result[0].number_of_images, 3)
        self.assertEqual(result[0].start_sequence, 7)
        self.assertEqual(result[1:], original[1:])
        self.assertEqual(len(self.save_calls), 1)
        self.assertIs(self.save_calls[0]["image"], selected_frames)
        self.assertEqual(len(self.save_calls[0]["image"]), 3)
        self.assertIsNone(self.save_calls[0]["quality"])

    def test_diskimage_rejects_latent_output(self):
        with self.assertRaisesRegex(RuntimeError, "VAE is connected"):
            module._save_loaded_frames_to_disk(
                image={"samples": torch.rand(2, 4, 8, 8)},
                prefix="selected",
                start_sequence=0,
                output_dir="/output",
                format="png",
                num_workers=1,
                compression_level=6,
                quality=95,
            )

    def test_meta_batch_chunks_use_consecutive_sequence_numbers(self):
        meta_batch = FakeMetaBatch()
        first = torch.rand(2, 8, 8, 3)
        second = torch.rand(3, 8, 8, 3)

        with self.support_patch():
            first_disk_image = module._save_loaded_frames_to_disk(
                image=first,
                prefix="selected",
                start_sequence=10,
                output_dir="/output",
                format="png",
                num_workers=1,
                compression_level=6,
                quality=95,
                meta_batch=meta_batch,
                unique_id="load-node",
                reset_meta_batch_sequence=True,
            )
            second_disk_image = module._save_loaded_frames_to_disk(
                image=second,
                prefix="selected",
                start_sequence=10,
                output_dir="/output",
                format="png",
                num_workers=1,
                compression_level=6,
                quality=95,
                meta_batch=meta_batch,
                unique_id="load-node",
                reset_meta_batch_sequence=False,
            )

        self.assertEqual(first_disk_image.start_sequence, 10)
        self.assertEqual(second_disk_image.start_sequence, 12)
        self.assertEqual(
            [call["start_sequence"] for call in self.save_calls],
            [10, 12],
        )


if __name__ == "__main__":
    unittest.main()


class VideoCombineDiskImageTests(unittest.TestCase):
    def test_schema_keeps_existing_inputs_and_orders_prefix_controls_last(self):
        from videohelpersuite import nodes

        inputs = nodes.VideoCombine.INPUT_TYPES()
        optional = list(inputs["optional"])
        self.assertEqual(optional[:3], ["audio", "meta_batch", "vae"])
        self.assertEqual(optional[-3:], ["disk_image_workers", "replace_full_audio", "prefix_video"])
        workers = inputs["optional"]["disk_image_workers"]
        self.assertEqual(workers[0], "INT")
        self.assertEqual({key: workers[1][key] for key in ("default", "min", "step")},
                         {"default": 2, "min": 1, "step": 1})
        self.assertNotIn("max", workers[1])

    def test_disk_workers_are_per_run_and_keep_frame_order(self):
        import sys
        import tempfile
        from PIL import Image
        from videohelpersuite import nodes

        class DiskImage:
            prefetch_count = 99

            def __init__(self):
                self.calls = []
                self.frames = [torch.full((8, 8, 3), value) for value in (0., .5, 1.)]

            def __len__(self):
                return len(self.frames)

            def iter_with_prefetch(self, prefetch_count=None):
                self.calls.append(prefetch_count)
                return iter(self.frames)

            def __getitem__(self, index):
                raise AssertionError("DiskImage must use the prefetch iterator")

        disk = DiskImage()
        with tempfile.TemporaryDirectory() as directory,              mock.patch.dict(sys.modules, {"vtsUtils": SimpleNamespace(DiskImage=DiskImage)}),              mock.patch.object(nodes.folder_paths, "get_output_directory", return_value=directory),              mock.patch.object(nodes.folder_paths, "get_save_image_path",
                               return_value=(directory, "frames", 1, "", "frames")):
            for worker in (None, 1, 3, 4097):
                kwargs = {} if worker is None else {"disk_image_workers": worker}
                result = nodes.VideoCombine().combine_video(
                    images=disk, frame_rate=8, loop_count=0, filename_prefix="frames",
                    format="image/gif", save_output=True, **kwargs)
                path = next(path for path in result["result"][0][1] if path.endswith(".gif"))
                with Image.open(path) as gif:
                    levels = []
                    for index in range(gif.n_frames):
                        gif.seek(index)
                        levels.append(gif.convert("RGB").getpixel((0, 0))[0])
                self.assertEqual(levels, [0, 128, 255])
        self.assertEqual(disk.calls, [2, 1, 3, 4097])
        self.assertEqual(disk.prefetch_count, 99)
