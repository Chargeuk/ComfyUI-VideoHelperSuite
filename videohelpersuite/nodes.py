import os
import sys
import json
import subprocess
import numpy as np
import re
import datetime
from typing import List
import torch
from PIL import Image, ExifTags
from PIL.PngImagePlugin import PngInfo
from pathlib import Path
from string import Template
import itertools
import functools
import shutil
import tempfile
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import folder_paths
from .logger import logger
from .image_latent_nodes import *
from .load_video_nodes import LoadVideoUpload, LoadVideoPath, LoadVideoFFmpegUpload, LoadVideoFFmpegPath, LoadImagePath
from .load_images_nodes import LoadImagesFromDirectoryUpload, LoadImagesFromDirectoryPath
from .batched_nodes import VAEEncodeBatched, VAEDecodeBatched
from .utils import ffmpeg_path, get_audio, hash_path, validate_path, requeue_workflow, \
        gifski_path, calculate_file_hash, strip_path, try_download_video, is_url, \
        imageOrLatent, BIGMAX, merge_filter_args, ENCODE_ARGS, floatOrInt, cached, \
        ContainsAll
from comfy.utils import ProgressBar
from comfy_api.v0_0_2 import IO

if 'VHS_video_formats' not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["VHS_video_formats"] = ((),{".json"})
if len(folder_paths.folder_names_and_paths['VHS_video_formats'][1]) == 0:
    folder_paths.folder_names_and_paths["VHS_video_formats"][1].add(".json")
audio_extensions = ['mp3', 'mp4', 'wav', 'ogg', 'opus', 'flac', 'm4a']

def flatten_list(l):
    ret = []
    for e in l:
        if isinstance(e, list):
            ret.extend(e)
        else:
            ret.append(e)
    return ret

def iterate_format(video_format, for_widgets=True):
    """Provides an iterator over widgets, or arguments"""
    def indirector(cont, index):
        if isinstance(cont[index], list) and (not for_widgets
          or len(cont[index])> 1 and not isinstance(cont[index][1], dict)):
            inp = yield cont[index]
            if inp is not None:
                cont[index] = inp
                yield
    for k in video_format:
        if k == "extra_widgets":
            if for_widgets:
                yield from video_format["extra_widgets"]
        elif k.endswith("_pass"):
            for i in range(len(video_format[k])):
                yield from indirector(video_format[k], i)
            if not for_widgets:
                video_format[k] = flatten_list(video_format[k])
        else:
            yield from indirector(video_format, k)

base_formats_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "video_formats")
@cached(5)
def get_video_formats():
    format_files = {}
    for format_name in folder_paths.get_filename_list("VHS_video_formats"):
        format_files[format_name] = folder_paths.get_full_path("VHS_video_formats", format_name)
    for item in os.scandir(base_formats_dir):
        if not item.is_file() or not item.name.endswith('.json'):
            continue
        format_files[item.name[:-5]] = item.path
    formats = []
    format_widgets = {}
    for format_name, path in format_files.items():
        with open(path, 'r') as stream:
            video_format = json.load(stream)
        if "gifski_pass" in video_format and gifski_path is None:
            #Skip format
            continue
        widgets = list(iterate_format(video_format))
        formats.append("video/" + format_name)
        if (len(widgets) > 0):
            format_widgets["video/"+ format_name] = widgets
    return formats, format_widgets

def apply_format_widgets(format_name, kwargs):
    if os.path.exists(os.path.join(base_formats_dir, format_name + ".json")):
        video_format_path = os.path.join(base_formats_dir, format_name + ".json")
    else:
        video_format_path = folder_paths.get_full_path("VHS_video_formats", format_name)
    with open(video_format_path, 'r') as stream:
        video_format = json.load(stream)
    for w in iterate_format(video_format):
        if w[0] not in kwargs:
            if len(w) > 2 and 'default' in w[2]:
                default = w[2]['default']
            else:
                if type(w[1]) is list:
                    default = w[1][0]
                else:
                    #NOTE: This doesn't respect max/min, but should be good enough as a fallback to a fallback to a fallback
                    default = {"BOOLEAN": False, "INT": 0, "FLOAT": 0, "STRING": ""}[w[1]]
            kwargs[w[0]] = default
            logger.warn(f"Missing input for {w[0]} has been set to {default}")
    wit = iterate_format(video_format, False)
    for w in wit:
        while isinstance(w, list):
            if len(w) == 1:
                #TODO: mapping=kwargs should be safer, but results in key errors, investigate why
                w = [Template(x).substitute(**kwargs) for x in w[0]]
                break
            elif isinstance(w[1], dict):
                w = w[1][str(kwargs[w[0]])]
            elif len(w) > 3:
                w = Template(w[3]).substitute(val=kwargs[w[0]])
            else:
                w = str(kwargs[w[0]])
        wit.send(w)
    return video_format

def tensor_to_int(tensor, bits):
    tensor = tensor.cpu().numpy() * (2**bits-1) + 0.5
    return np.clip(tensor, 0, (2**bits-1))
def tensor_to_shorts(tensor):
    return tensor_to_int(tensor, 16).astype(np.uint16)
def tensor_to_bytes(tensor):
    return tensor_to_int(tensor, 8).astype(np.uint8)

def ffmpeg_process(args, video_format, video_metadata, file_path, env, fail_on_error=False):

    res = None
    frame_data = yield
    total_frames_output = 0
    if video_format.get('save_metadata', 'False') != 'False':
        os.makedirs(folder_paths.get_temp_directory(), exist_ok=True)
        # Concurrent background and synchronous jobs need independent metadata files.
        with tempfile.TemporaryDirectory(prefix="vhs-metadata-", dir=folder_paths.get_temp_directory()) as metadata_dir:
            metadata_path = os.path.join(metadata_dir, "metadata.txt")
            #metadata from file should  escape = ; # \ and newline
            def escape_ffmpeg_metadata(key, value):
                value = str(value)
                value = value.replace("\\","\\\\")
                value = value.replace(";","\\;")
                value = value.replace("#","\\#")
                value = value.replace("=","\\=")
                value = value.replace("\n","\\\n")
                return f"{key}={value}"

            with open(metadata_path, "w") as f:
                f.write(";FFMETADATA1\n")
                if "prompt" in video_metadata:
                    f.write(escape_ffmpeg_metadata("prompt", json.dumps(video_metadata["prompt"])) + "\n")
                if "workflow" in video_metadata:
                    f.write(escape_ffmpeg_metadata("workflow", json.dumps(video_metadata["workflow"])) + "\n")
                for k, v in video_metadata.items():
                    if k not in ["prompt", "workflow"]:
                        f.write(escape_ffmpeg_metadata(k, json.dumps(v)) + "\n")

            m_args = args[:1] + ["-i", metadata_path] + args[1:] + ["-metadata", "creation_time=now", "-movflags", "use_metadata_tags"]
            with subprocess.Popen(m_args + [file_path], stderr=subprocess.PIPE,
                                  stdin=subprocess.PIPE, env=env) as proc:
                try:
                    while frame_data is not None:
                        proc.stdin.write(frame_data)
                        #TODO: skip flush for increased speed
                        frame_data = yield
                        total_frames_output+=1
                    proc.stdin.flush()
                    proc.stdin.close()
                    res = proc.stderr.read()
                except BrokenPipeError as e:
                    err = proc.stderr.read()
                    #Check if output file exists. If it does, the re-execution
                    #will also fail. This obscures the cause of the error
                    #and seems to never occur concurrent to the metadata issue
                    if os.path.exists(file_path):
                        raise Exception("An error occurred in the ffmpeg subprocess:\n" \
                                + err.decode(*ENCODE_ARGS))
                    #Res was not set
                    print(err.decode(*ENCODE_ARGS), end="", file=sys.stderr)
                    logger.warn("An error occurred when saving with metadata")
    if res != b'':
        with subprocess.Popen(args + [file_path], stderr=subprocess.PIPE,
                              stdin=subprocess.PIPE, env=env) as proc:
            try:
                while frame_data is not None:
                    proc.stdin.write(frame_data)
                    frame_data = yield
                    total_frames_output+=1
                proc.stdin.flush()
                proc.stdin.close()
                res = proc.stderr.read()
            except BrokenPipeError as e:
                res = proc.stderr.read()
                raise Exception("An error occurred in the ffmpeg subprocess:\n" \
                        + res.decode(*ENCODE_ARGS))
    # Existing synchronous behavior is preserved; background jobs must report failures.
    if fail_on_error and proc.returncode != 0:
        raise RuntimeError("FFmpeg exited with status " + str(proc.returncode) + ": "
                           + res.decode(*ENCODE_ARGS))
    yield total_frames_output
    if len(res) > 0:
        print(res.decode(*ENCODE_ARGS), end="", file=sys.stderr)

def gifski_process(args, dimensions, frame_rate, video_format, file_path, env):
    frame_data = yield
    with subprocess.Popen(args + video_format['main_pass'] + ['-f', 'yuv4mpegpipe', '-'],
                          stderr=subprocess.PIPE, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, env=env) as procff:
        with subprocess.Popen([gifski_path] + video_format['gifski_pass']
                              + ['-W', f'{dimensions[0]}', '-H', f'{dimensions[1]}']
                              + ['-r', f'{frame_rate}']
                              + ['-q', '-o', file_path, '-'], stderr=subprocess.PIPE,
                              stdin=procff.stdout, stdout=subprocess.PIPE,
                              env=env) as procgs:
            try:
                while frame_data is not None:
                    procff.stdin.write(frame_data)
                    frame_data = yield
                procff.stdin.flush()
                procff.stdin.close()
                resff = procff.stderr.read()
                resgs = procgs.stderr.read()
                outgs = procgs.stdout.read()
            except BrokenPipeError as e:
                procff.stdin.close()
                resff = procff.stderr.read()
                resgs = procgs.stderr.read()
                raise Exception("An error occurred while creating gifski output\n" \
                        + "Make sure you are using gifski --version >=1.32.0\nffmpeg: " \
                        + resff.decode(*ENCODE_ARGS) + '\ngifski: ' + resgs.decode(*ENCODE_ARGS))
    if len(resff) > 0:
        print(resff.decode(*ENCODE_ARGS), end="", file=sys.stderr)
    if len(resgs) > 0:
        print(resgs.decode(*ENCODE_ARGS), end="", file=sys.stderr)
    #should always be empty as the quiet flag is passed
    if len(outgs) > 0:
        print(outgs.decode(*ENCODE_ARGS))

def to_pingpong(inp):
    if not hasattr(inp, "__getitem__"):
        inp = list(inp)
    yield from inp
    for i in range(len(inp)-2,0,-1):
        yield inp[i]


def _prefix_entry_description(path):
    # Do not print arbitrary objects that may contain unrelated workflow data.
    if isinstance(path, str) or path is None or type(path) in (int, float, bool):
        return repr(path)
    return f"<{type(path).__name__}>"


def _check_prefix_file(path, index, source):
    label = f"prefix_video {source} entry {index} ({_prefix_entry_description(path)})"
    if not isinstance(path, str):
        raise ValueError(f"{label}: expected a string path, got {type(path).__name__}")
    if os.path.isfile(path):
        return
    if os.path.isdir(path):
        reason = "is a directory, not a file"
    elif os.path.lexists(path):
        reason = "is not a regular file or is inaccessible"
    else:
        reason = "does not exist or is inaccessible"
    location = ""
    if not os.path.isabs(path):
        try:
            location = f"; resolved relative to {os.getcwd()!r} as {os.path.abspath(path)!r}"
        except OSError:
            location = "; current working directory is unavailable for this relative path"
    raise ValueError(f"{label}: {reason}{location}")


def _prefix_string_entries(value):
    return [(i, line) for i, line in enumerate(value.splitlines(), 1) if line.strip()]


def resolve_prefix_video(value):
    """VHS output includes a preview and possibly a silent intermediate."""
    if value is None or value == "":
        return []
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], bool):
        candidates = []
        first = None
        has_first = False
        for index, path in enumerate(value[1], 1):
            if not has_first:
                first, has_first = path, True
            if isinstance(path, str) and os.path.splitext(path)[1].lower() in (".mp4", ".mkv", ".webm", ".mov"):
                candidates.append((index, path))
        if value[1] and not candidates:
            entry = f" entry 1 ({_prefix_entry_description(first)})" if has_first else ""
            raise ValueError(f"prefix_video VHS_FILENAMES{entry}: no supported video in output")
        if not candidates:
            return []
        index, path = candidates[-1]
        _check_prefix_file(path, index, "VHS_FILENAMES")
        return [path]
    if isinstance(value, str):
        entries = _prefix_string_entries(value)
    elif isinstance(value, (list, tuple)):
        entries = list(enumerate(value, 1))
    else:
        raise ValueError(f"prefix_video must be video paths or a VHS_FILENAMES output; got {type(value).__name__}")
    for index, path in entries:
        _check_prefix_file(path, index, "path")
    return [path for _, path in entries]


def compose_prefix_video(prefix_paths, tail_path, output_path, video_format, bitrate_arg,
                         dimensions, frame_rate, env, replacement_audio=None):
    started = time.monotonic()
    probe = shutil.which("ffprobe", path=env.get("PATH"))
    if not probe:
        sibling = os.path.join(os.path.dirname(ffmpeg_path), "ffprobe")
        probe = sibling if os.path.isfile(sibling) else None
    if not probe:
        raise RuntimeError("prefix_video requires ffprobe to inspect video streams")
    paths = prefix_paths + [tail_path]
    probe_started = time.monotonic()
    info = []
    for path in paths:
        try:
            result = subprocess.run([probe, "-v", "error", "-show_streams", "-show_format",
                                     "-show_data_hash", "sha256", "-of", "json", path],
                                    capture_output=True, check=True, env=env)
            data = json.loads(result.stdout)
            video = next(x for x in data["streams"] if x["codec_type"] == "video" and not x.get("disposition", {}).get("attached_pic"))
            raw_duration = video.get("duration")
            if raw_duration in (None, "", "N/A"):
                raw_duration = data.get("format", {}).get("duration")
            source_duration = float(raw_duration) if raw_duration not in (None, "", "N/A") else None
            info.append([video, any(x["codec_type"] == "audio" for x in data["streams"]), None, source_duration])
        except (subprocess.CalledProcessError, KeyError, StopIteration, ValueError) as e:
            raise ValueError(f"Could not inspect video segment {path}: {e}") from e

    fps = Fraction(str(frame_rate)).limit_denominator(1000000)
    keys = ("index", "codec_name", "profile", "level", "width", "height", "pix_fmt", "sample_aspect_ratio",
            "r_frame_rate", "avg_frame_rate", "time_base", "extradata_hash", "color_range",
            "color_space", "color_transfer", "color_primaries", "field_order")
    tail = info[-1][0]
    reasons = []
    if not tail.get("extradata_hash"):
        reasons.append(f"{tail_path!r}: codec headers unavailable (extradata_hash={tail.get('extradata_hash')!r})")
    def square(video):
        if video.get("sample_aspect_ratio") not in (None, "", "N/A", "1:1", "1/1"):
            return False
        dar = video.get("display_aspect_ratio")
        if dar in (None, "", "N/A", "0:1"):
            return True
        try:
            return Fraction(dar.replace(":", "/")) == Fraction(int(video["width"]), int(video["height"]))
        except (ValueError, KeyError, ZeroDivisionError):
            return False
    for path, (video, _, _, _) in zip(paths[:-1], info[:-1]):
        for key in keys:
            a, b = video.get(key), tail.get(key)
            if a == b or key == "avg_frame_rate":
                continue
            if key == "sample_aspect_ratio" and square(video) and square(tail):
                logger.info(f"prefix_video: {path!r} {key}={a!r}, tail {tail_path!r}={b!r}: accepted square/unspecified SAR with no contradictory display aspect ratio")
                continue
            reasons.append(f"{path!r} {key}={a!r}, tail {tail_path!r}={b!r}")

    # Packet scans are conditional: missing frame counts or differing reported averages
    # need actual presentation timestamps to establish duration and detect gaps.
    averages_differ = any(v.get("avg_frame_rate") != tail.get("avg_frame_rate") for v, _, _, _ in info)
    for path, item in zip(paths, info):
        video = item[0]
        try:
            try:
                count = int(video.get("nb_frames") or 0)
            except ValueError:
                count = 0
            try:
                average = Fraction(video.get("avg_frame_rate") or "0")
            except (ValueError, ZeroDivisionError):
                average = Fraction(0)
            time_base = Fraction(video["time_base"])
            if count <= 0 or averages_differ or average != fps:
                packets = subprocess.run([probe, "-v", "error", "-select_streams", str(video["index"]),
                    "-show_packets", "-show_entries", "packet=pts", "-of", "json", path],
                    capture_output=True, check=True, env=env)
                stamps = sorted(int(packet["pts"]) for packet in json.loads(packets.stdout)["packets"])
                count = len(stamps)
                if not count:
                    raise ValueError("no video packets")
                # Compare every timestamp to the requested rational grid, allowing one
                # time-base tick for quantization, including accumulated timing drift.
                problem = None
                if count < 3:
                    problem = f"only {count} packets, fewer than 3 needed to establish cadence"
                elif time_base <= 0:
                    problem = f"invalid time_base={video.get('time_base')!r}"
                else:
                    for i, stamp in enumerate(stamps):
                        observed = (stamp - stamps[0]) * time_base
                        expected = Fraction(i, 1) / fps
                        if abs(observed - expected) > time_base:
                            problem = f"packet {i}: observed offset {observed}, expected {expected} seconds (PTS {stamp}, first PTS {stamps[0]})"
                            break
                if problem:
                    reasons.append(f"{path!r} avg_frame_rate={video.get('avg_frame_rate')!r}, tail {tail_path!r}={tail.get('avg_frame_rate')!r}: {problem}; requested {fps}, time_base={video.get('time_base')!r}")
                elif averages_differ or average != fps:
                    logger.info(f"prefix_video: {path!r} avg_frame_rate={video.get('avg_frame_rate')!r}, tail {tail_path!r}={tail.get('avg_frame_rate')!r}: accepted {count} packet timestamps at {fps} within time_base={video.get('time_base')!r}")
            item[2] = float(Fraction(count, 1) / fps)
        except (ValueError, KeyError, ZeroDivisionError, subprocess.CalledProcessError) as e:
            reasons.append(f"{path!r}: cannot establish video cadence/duration: {e}; avg_frame_rate={video.get('avg_frame_rate')!r}, tail {tail_path!r}={tail.get('avg_frame_rate')!r}")
            item[2] = item[3]
            if not item[2] or item[2] <= 0:
                raise ValueError(f"Could not determine video duration for {path}") from e
    compatible = not reasons
    if not compatible:
        # A normalized clip retains its source playback duration even when its
        # frame rate differs; audio must follow that duration, not count/target fps.
        for path, item in zip(paths, info):
            if item[3] is not None and item[3] > 0:
                item[2] = item[3]
            else:
                logger.info(f"prefix_video: {path!r} source duration unavailable; using packet-derived duration {item[2]:.9f}s")
    any_audio = replacement_audio is not None or any(item[1] for item in info)
    route = "video stream copy (no video re-encode)" if compatible else "video re-encode (" + "; ".join(reasons) + ")"
    logger.info(f"prefix_video: {route}; " +
                ("replacement audio encoded separately" if replacement_audio else
                 "segment audio encoded separately" if any_audio else "no audio"))
    probe_elapsed = time.monotonic() - probe_started
    logger.info(f"prefix_video: probe/check {probe_elapsed:.2f}s")
    temp_paths = []
    try:
        fd, temp_output = tempfile.mkstemp(prefix=".vhs-prefix-", suffix="." + video_format["extension"],
                                           dir=os.path.dirname(output_path))
        os.close(fd)
        temp_paths.append(temp_output)
        args = [ffmpeg_path, "-v", "error", "-y"]
        filters = []
        if compatible:
            fd, concat_file = tempfile.mkstemp(prefix=".vhs-prefix-", suffix=".txt",
                                               dir=os.path.dirname(output_path), text=True)
            temp_paths.append(concat_file)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write("ffconcat version 1.0\n")
                for path, (video, _, duration, _) in zip(paths, info):
                    f.write("file '" + os.path.abspath(path).replace("'", "'\\''") + "'\n")
                    # Audio pre-roll can make the container start earlier than video.
                    # Anchor each segment to its own video start, not container start.
                    video_start = video.get("start_time")
                    if video_start is not None:
                        f.write(f"inpoint {video_start}\n")
                    f.write(f"duration {duration:.9f}\n")
            args += ["-f", "concat", "-safe", "0", "-i", concat_file]
            if any_audio and replacement_audio is None:
                for path in paths:
                    args += ["-i", path]
            video_map = ["-map", "0:V:0", "-c:v", "copy"]
            audio_offset = 1
        else:
            for path in paths:
                args += ["-i", path]
            for i in range(len(paths)):
                filters.append(f"[{i}:V:0]setpts=PTS-STARTPTS,scale={dimensions[0]}:{dimensions[1]},"
                               f"setsar=1,fps={frame_rate}[v{i}]")
            # The temporary output is already exclusively created by this job.
            main_pass = [arg for arg in video_format["main_pass"] if arg != "-n"]
            preset_filters = []
            while "-vf" in main_pass:
                index = main_pass.index("-vf")
                preset_filters.append(main_pass[index + 1])
                del main_pass[index:index + 2]
            filters.append("".join(f"[v{i}]" for i in range(len(paths))) +
                           f"concat=n={len(paths)}:v=1:a=0" +
                           ("," + ",".join(preset_filters) if preset_filters else "") + "[outv]")
            video_map = ["-map", "[outv]"] + main_pass + bitrate_arg
            audio_offset = 0
        if replacement_audio is not None:
            replacement_index = 1 if compatible else len(paths)
            args += replacement_audio[0]
            duration = sum(item[2] for item in info)
            filters.append(f"[{replacement_index}:a:0]aresample=48000,"
                           f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
                           f"apad,atrim=duration={duration:.9f},asetpts=PTS-STARTPTS[outa]")
        elif any_audio:
            for i, (_, has_audio, duration, _) in enumerate(info):
                if has_audio:
                    filters.append(f"[{i + audio_offset}:a:0]aresample=48000,"
                                   f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
                                   f"apad,atrim=duration={duration:.9f},asetpts=PTS-STARTPTS[a{i}]")
                else:
                    filters.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={duration:.9f}[a{i}]")
            filters.append("".join(f"[a{i}]" for i in range(len(paths))) +
                           f"concat=n={len(paths)}:v=0:a=1[outa]")
        if filters:
            args += ["-filter_complex", ";".join(filters)]
        args += video_map
        if any_audio:
            args += ["-map", "[outa]"] + video_format.get("audio_pass", ["-c:a", "libopus"])
        else:
            args += ["-an"]
        join_started = time.monotonic()
        try:
            subprocess.run(args + [temp_output], input=replacement_audio[1] if replacement_audio else None,
                           capture_output=True, check=True, env=env)
        except subprocess.CalledProcessError as e:
            raise RuntimeError("prefix_video FFmpeg composition failed:\n" +
                               e.stderr.decode(*ENCODE_ARGS)) from e
        join_elapsed = time.monotonic() - join_started
        logger.info(f"prefix_video: {'stream-copy join' if compatible else 'normalized encode'} with "
                    f"{'replacement audio' if replacement_audio else 'segment audio' if any_audio else 'no audio'} "
                    f"(combined FFmpeg invocation) {join_elapsed:.2f}s")
        # Reserve the destination exclusively; replace only our own placeholder.
        reservation = os.open(output_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
        os.close(reservation)
        try:
            os.replace(temp_output, output_path)
        except Exception:
            os.remove(output_path)
            raise
        logger.info(f"prefix_video: {'stream copy' if compatible else 'normalized encode'} "
                    f"{len(paths)} segments to {output_path} in {time.monotonic() - started:.2f}s")
        return probe_elapsed, join_elapsed, 'stream-copy join' if compatible else 'normalized encode'
    finally:
        for path in temp_paths:
            if os.path.exists(path):
                os.remove(path)

# One worker preserves dependencies between successive loop outputs.
_background_encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="VHS-encode")
_combine_lock = threading.RLock()


def _reserve_video_number(folder, filename):
    matcher = re.compile(f"{re.escape(filename)}_(\\d+)\\D*\\..+", re.IGNORECASE)
    while True:
        counter = max((int(m.group(1)) for name in os.listdir(folder)
                       if (m := matcher.fullmatch(name))), default=0) + 1
        marker = os.path.join(folder, f"{filename}_{counter:05}.vhs-reserved")
        try:
            fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
            return counter, marker
        except FileExistsError:
            continue


class VideoCombine:
    VTS_AUDIO_WIDGETS_LAST = ("disk_image_workers", "replace_full_audio", "prefix_video", "background_encode")

    @classmethod
    def INPUT_TYPES(s):
        ffmpeg_formats, format_widgets = get_video_formats()
        format_widgets["image/webp"] = [['lossless', "BOOLEAN", {'default': True}]]
        return {
            "required": {
                "images": (imageOrLatent,),
                "frame_rate": (
                    floatOrInt,
                    {"default": 8, "min": 1, "step": 1},
                ),
                "loop_count": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
                "filename_prefix": ("STRING", {"default": "AnimateDiff"}),
                "format": (["image/gif", "image/webp"] + ffmpeg_formats, {'formats': format_widgets}),
                "pingpong": ("BOOLEAN", {"default": False}),
                "save_output": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "audio": ("AUDIO",),
                "meta_batch": ("VHS_BatchManager",),
                "vae": ("VAE",),
                "disk_image_workers": ("INT", {"default": 2, "min": 1, "step": 1, "tooltip": "Number of workers used to read DiskImage frames."}),
                "replace_full_audio": ("BOOLEAN", {"default": False, "tooltip": "Use connected audio across the entire prefixed video."}),
                "prefix_video": ("VHS_FILENAMES,STRING", {"default": "", "multiline": True}),
                "background_encode": ("BOOLEAN", {"default": False, "tooltip": "Return filenames immediately and encode in the background."}),
            },
            "hidden": ContainsAll({
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
                "dynprompt": "DYNPROMPT"
            }),
        }

    # RETURN_TYPES = ()
    RETURN_TYPES = ("VHS_FILENAMES",)
    RETURN_NAMES = ("Filenames",)
    OUTPUT_NODE = True
    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢"
    FUNCTION = "combine_video"

    def combine_video(
        self,
        frame_rate: int,
        loop_count: int,
        images=None,
        latents=None,
        filename_prefix="AnimateDiff",
        format="image/gif",
        pingpong=False,
        save_output=True,
        prompt=None,
        extra_pnginfo=None,
        audio=None,
        unique_id=None,
        manual_format_widgets=None,
        meta_batch=None,
        vae=None,
        disk_image_workers=2,
        replace_full_audio=False,
        prefix_video=None,
        background_encode=False,
        dynprompt=None,
        **kwargs
    ):
        args = dict(frame_rate=frame_rate, loop_count=loop_count, images=images, latents=latents,
                    filename_prefix=filename_prefix, format=format, pingpong=pingpong,
                    save_output=save_output, prompt=prompt, extra_pnginfo=extra_pnginfo,
                    audio=audio, unique_id=unique_id, manual_format_widgets=manual_format_widgets,
                    meta_batch=meta_batch, vae=vae, disk_image_workers=disk_image_workers,
                    replace_full_audio=replace_full_audio, prefix_video=prefix_video, **kwargs)
        if images is None and latents is None:
            return ((save_output, []),)
        if latents is None and isinstance(images, torch.Tensor) and images.size(0) == 0:
            return ((save_output, []),)
        if background_encode and (meta_batch is not None or vae is not None or latents is not None):
            raise ValueError("background_encode does not support meta batches or latent/VAE input")
        if background_encode and not format.startswith("video/"):
            raise ValueError("background_encode requires an FFmpeg video container format")

        output_dir = folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory()
        folder, filename, _, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, output_dir)
        # Meta batches retain their existing streaming lifecycle; lock allocation for their first chunk.
        if meta_batch is not None:
            with _combine_lock:
                return self._combine_video(**args)
        with _combine_lock:
            counter, marker = _reserve_video_number(folder, filename)
        args['_reserved_counter'] = counter
        args['_reserved_output'] = (folder, filename, subfolder)
        if not background_encode:
            try:
                return self._combine_video(**args)
            finally:
                os.unlink(marker)

        try:
            options = dict(kwargs)
            if manual_format_widgets is not None:
                options.update(manual_format_widgets)
            # Preset output extensions do not depend on frame data for supported containers.
            options['has_alpha'] = False
            video_format = apply_format_widgets(format.split('/', 1)[1], options)
            extension = video_format.get('extension', '').lower()
            if extension not in ('mp4', 'mkv', 'webm', 'mov') or any(
                    key in video_format for key in ('gifski_pass', 'pre_pass', 'inputs_main_pass')):
                raise ValueError("background_encode requires a standard FFmpeg video container preset")
            if isinstance(prefix_video, tuple) and len(prefix_video) == 2 and isinstance(prefix_video[0], bool):
                has_prefix = bool(prefix_video[1])
            elif isinstance(prefix_video, str):
                has_prefix = bool(_prefix_string_entries(prefix_video))
            else:
                has_prefix = bool(prefix_video)
            if has_prefix and replace_full_audio and audio is None:
                raise ValueError("replace_full_audio requires connected audio when prefix_video is set")
            if audio is not None and hasattr(audio, 'ffmpeg_input_args') and audio.ffmpeg_input_args() is None:
                audio = audio.materialize(device='cpu')
                args['audio'] = audio
            try:
                waveform = audio['waveform'] if audio is not None else None
            except (KeyError, TypeError):
                waveform = None
            stem = f"{filename}_{counter:05}"
            paths = [os.path.join(folder, stem + '.webp'), os.path.join(folder, stem + '.' + extension)]
            if waveform is not None and not (has_prefix and replace_full_audio):
                paths.append(os.path.join(folder, stem + '-audio.' + extension))
            if has_prefix:
                paths.append(os.path.join(folder, stem + '-combined.' + extension))

            from server import PromptServer
            from comfy_execution.utils import get_executing_context
            server = PromptServer.instance
            context = get_executing_context()
            node_id = context.node_id if context else unique_id
            display_id = dynprompt.get_display_node_id(node_id) if dynprompt is not None else unique_id
            client_id = server.client_id
            prompt_id = context.prompt_id if context else None
            stage = tempfile.mkdtemp(prefix='.vhs-encode-', dir=folder)
            args['_staging_folder'] = stage

            def encode():
                try:
                    result = self._combine_video(**args)
                    produced = result['result'][0][1]
                    actual = [os.path.join(folder, os.path.basename(path)) for path in produced]
                    if actual != paths:
                        raise RuntimeError("Background encoder produced unexpected output filenames")
                    for source, dest in zip(produced, actual):
                        if os.path.exists(source):
                            os.replace(source, dest)
                    preview = result['ui']['gifs'][0]
                    preview['fullpath'] = actual[-1]
                    preview['subfolder'] = subfolder
                    if client_id is not None:
                        server.send_sync('VHS_background_encode', {'node': display_id, 'prompt_id': prompt_id,
                                         'preview': preview}, client_id)
                except Exception as exc:
                    logger.exception("Background video encoding failed")
                    if client_id is not None:
                        server.send_sync('VHS_background_encode', {'node': display_id, 'prompt_id': prompt_id,
                                         'error': str(exc)}, client_id)
                finally:
                    shutil.rmtree(stage, ignore_errors=True)
                    os.unlink(marker)
            _background_encoder.submit(encode)
            return {'ui': {}, 'result': ((save_output, paths),)}
        except Exception:
            os.unlink(marker)
            raise

    def _combine_video(
        self, frame_rate, loop_count, images=None, latents=None, filename_prefix="AnimateDiff",
        format="image/gif", pingpong=False, save_output=True, prompt=None, extra_pnginfo=None,
        audio=None, unique_id=None, manual_format_widgets=None, meta_batch=None, vae=None,
        disk_image_workers=2, replace_full_audio=False, prefix_video=None,
        _reserved_counter=None, _staging_folder=None, _reserved_output=None, **kwargs
    ):
        combine_started = time.monotonic()
        prefix_paths = resolve_prefix_video(prefix_video)
        if prefix_paths and replace_full_audio and audio is None:
            raise ValueError("replace_full_audio requires connected audio when prefix_video is set")
        if prefix_paths and not format.startswith("video/"):
            raise ValueError("prefix_video requires a supported FFmpeg video container format")
        if latents is not None:
            images = latents
        if images is None:
            return ((save_output, []),)
        if vae is not None:
            if isinstance(images, dict):
                images = images['samples']
            else:
                vae = None

        if isinstance(images, torch.Tensor) and images.size(0) == 0:
            return ((save_output, []),)
        num_frames = len(images)
        pbar = ProgressBar(num_frames)
        if _staging_folder is not None:
            # The global hook belongs to the currently executing prompt, not this worker.
            pbar.hook = None
        if vae is not None:
            downscale_ratio = getattr(vae, "downscale_ratio", 8)
            width = images.size(-1)*downscale_ratio
            height = images.size(-2)*downscale_ratio
            frames_per_batch = (1920 * 1080 * 16) // (width * height) or 1
            #Python 3.12 adds an itertools.batched, but it's easily replicated for legacy support
            def batched(it, n):
                while batch := tuple(itertools.islice(it, n)):
                    yield batch
            def batched_encode(images, vae, frames_per_batch):
                for batch in batched(iter(images), frames_per_batch):
                    image_batch = torch.from_numpy(np.array(batch))
                    yield from vae.decode(image_batch)
            images = batched_encode(images, vae, frames_per_batch)
            first_image = next(images)
            #repush first_image
            images = itertools.chain([first_image], images)
            #A single image has 3 dimensions. Discard higher dimensions
            while len(first_image.shape) > 3:
                first_image = first_image[0]
        else:
            try:
                from vtsUtils import DiskImage
            except ImportError:
                DiskImage = ()
            if isinstance(images, DiskImage):
                images = images.iter_with_prefetch(prefetch_count=disk_image_workers)
                first_image = next(images)
                images = itertools.chain([first_image], images)
            else:
                first_image = images[0]
                images = iter(images)
        # get output information
        output_dir = (
            folder_paths.get_output_directory()
            if save_output
            else folder_paths.get_temp_directory()
        )
        if _reserved_output is None:
            (
                full_output_folder,
                filename,
                _,
                subfolder,
                _,
            ) = folder_paths.get_save_image_path(filename_prefix, output_dir)
        else:
            full_output_folder, filename, subfolder = _reserved_output
        if _staging_folder is not None:
            full_output_folder = _staging_folder
        output_files = []

        metadata = PngInfo()
        video_metadata = {}
        if prompt is not None:
            metadata.add_text("prompt", json.dumps(prompt))
            video_metadata["prompt"] = prompt
        if extra_pnginfo is not None:
            for x in extra_pnginfo:
                metadata.add_text(x, json.dumps(extra_pnginfo[x]))
                video_metadata[x] = extra_pnginfo[x]
            extra_options = extra_pnginfo.get('workflow', {}).get('extra', {})
        else:
            extra_options = {}
        metadata.add_text("CreationTime", datetime.datetime.now().isoformat(" ")[:19])

        if _reserved_counter is not None:
            counter, output_process = _reserved_counter, None
        elif meta_batch is not None and unique_id in meta_batch.outputs:
            (counter, output_process) = meta_batch.outputs[unique_id]
        else:
            # comfy counter workaround
            max_counter = 0

            # Loop through the existing files
            matcher = re.compile(f"{re.escape(filename)}_(\\d+)\\D*\\..+", re.IGNORECASE)
            for existing_file in os.listdir(full_output_folder):
                # Check if the file matches the expected format
                match = matcher.fullmatch(existing_file)
                if match:
                    # Extract the numeric portion of the filename
                    file_counter = int(match.group(1))
                    # Update the maximum counter value if necessary
                    if file_counter > max_counter:
                        max_counter = file_counter

            # Increment the counter by 1 to get the next available value
            counter = max_counter + 1
            output_process = None

        # Define the desired resolution
        desired_resolution = (512, 512)  # Replace with your desired width and height

        # save first frame as webp to keep metadata
        first_image_file = f"{filename}_{counter:05}.webp"
        file_path = os.path.join(full_output_folder, first_image_file)
        if extra_options.get('VHS_MetadataImage', True) != False:
            image = Image.fromarray(tensor_to_bytes(first_image))
            
            # Calculate the aspect ratio
            aspect_ratio_height = desired_resolution[1] / image.height
            aspect_ratio_width = desired_resolution[0] / image.width
            aspect_ratio = max(aspect_ratio_width, aspect_ratio_height)
            
            # Resize the image while maintaining the aspect ratio
            new_size = (int(image.width * aspect_ratio), int(image.height * aspect_ratio))
            resized_image = image.resize(new_size, Image.LANCZOS)
            
            # Calculate the cropping box
            left = (resized_image.width - desired_resolution[0]) / 2
            top = (resized_image.height - desired_resolution[1]) / 2
            right = (resized_image.width + desired_resolution[0]) / 2
            bottom = (resized_image.height + desired_resolution[1]) / 2
            
            # Crop the image to the desired resolution
            cropped_image = resized_image.crop((left, top, right, bottom))
            
            # Save the cropped image as a WebP file
            cropped_image.save(
                file_path,
                format='WEBP',
                quality=80,  # You can adjust the quality parameter as needed
            )
        output_files.append(file_path)

        format_type, format_ext = format.split("/")
        if format_type == "image":
            if meta_batch is not None:
                raise Exception("Pillow('image/') formats are not compatible with batched output")
            image_kwargs = {}
            if format_ext == "gif":
                image_kwargs['disposal'] = 2
            if format_ext == "webp":
                #Save timestamp information
                exif = Image.Exif()
                exif[ExifTags.IFD.Exif] = {36867: datetime.datetime.now().isoformat(" ")[:19]}
                image_kwargs['exif'] = exif
                image_kwargs['lossless'] = kwargs.get("lossless", True)
            file = f"{filename}_{counter:05}.{format_ext}"
            file_path = os.path.join(full_output_folder, file)
            if pingpong:
                images = to_pingpong(images)
            def frames_gen(images):
                for i in images:
                    pbar.update(1)
                    yield Image.fromarray(tensor_to_bytes(i))
            frames = frames_gen(images)
            # Use pillow directly to save an animated image
            next(frames).save(
                file_path,
                format=format_ext.upper(),
                save_all=True,
                append_images=frames,
                duration=round(1000 / frame_rate),
                loop=loop_count,
                compress_level=4,
                **image_kwargs
            )
            output_files.append(file_path)
        else:
            # Use ffmpeg to save a video
            if ffmpeg_path is None:
                raise ProcessLookupError(f"ffmpeg is required for video outputs and could not be found.\nIn order to use video outputs, you must either:\n- Install imageio-ffmpeg with pip,\n- Place a ffmpeg executable in {os.path.abspath('')}, or\n- Install ffmpeg and add it to the system path.")

            if manual_format_widgets is not None:
                logger.warn("Format args can now be passed directly. The manual_format_widgets argument is now deprecated")
                kwargs.update(manual_format_widgets)

            has_alpha = first_image.shape[-1] == 4
            kwargs["has_alpha"] = has_alpha
            video_format = apply_format_widgets(format_ext, kwargs)
            if prefix_paths and (video_format.get("extension", "").lower() not in ("mp4", "mkv", "webm", "mov") or any(k in video_format for k in ("gifski_pass", "pre_pass", "inputs_main_pass"))):
                raise ValueError("prefix_video requires a supported FFmpeg video container preset")
            dim_alignment = video_format.get("dim_alignment", 2)
            if (first_image.shape[1] % dim_alignment) or (first_image.shape[0] % dim_alignment):
                #output frames must be padded
                to_pad = (-first_image.shape[1] % dim_alignment,
                          -first_image.shape[0] % dim_alignment)
                padding = (to_pad[0]//2, to_pad[0] - to_pad[0]//2,
                           to_pad[1]//2, to_pad[1] - to_pad[1]//2)
                padfunc = torch.nn.ReplicationPad2d(padding)
                def pad(image):
                    image = image.permute((2,0,1))#HWC to CHW
                    padded = padfunc(image.to(dtype=torch.float32))
                    return padded.permute((1,2,0))
                images = map(pad, images)
                dimensions = (-first_image.shape[1] % dim_alignment + first_image.shape[1],
                              -first_image.shape[0] % dim_alignment + first_image.shape[0])
                logger.warn("Output images were not of valid resolution and have had padding applied")
            else:
                dimensions = (first_image.shape[1], first_image.shape[0])
            if pingpong:
                if meta_batch is not None:
                    logger.error("pingpong is incompatible with batched output")
                images = to_pingpong(images)
                if num_frames > 2:
                    num_frames += num_frames -2
                    pbar.total = num_frames
            if loop_count > 0:
                loop_args = ["-vf", "loop=loop=" + str(loop_count)+":size=" + str(num_frames)]
            else:
                loop_args = []
            if video_format.get('input_color_depth', '8bit') == '16bit':
                images = map(tensor_to_shorts, images)
                if has_alpha:
                    i_pix_fmt = 'rgba64'
                else:
                    i_pix_fmt = 'rgb48'
            else:
                images = map(tensor_to_bytes, images)
                if has_alpha:
                    i_pix_fmt = 'rgba'
                else:
                    i_pix_fmt = 'rgb24'
            file = f"{filename}_{counter:05}.{video_format['extension']}"
            file_path = os.path.join(full_output_folder, file)
            bitrate_arg = []
            bitrate = video_format.get('bitrate')
            if bitrate is not None:
                bitrate_arg = ["-b:v", str(bitrate) + "M" if video_format.get('megabit') == 'True' else str(bitrate) + "K"]
            args = [ffmpeg_path, "-v", "error", "-f", "rawvideo", "-pix_fmt", i_pix_fmt,
                    # The image data is in an undefined generic RGB color space, which in practice means sRGB.
                    # sRGB has the same primaries and matrix as BT.709, but a different transfer function (gamma),
                    # called by the sRGB standard name IEC 61966-2-1. However, video hosting platforms like YouTube
                    # standardize on full BT.709 and will convert the colors accordingly. This last minute change
                    # in colors can be confusing to users. We can counter it by lying about the transfer function
                    # on a per format basis, i.e. for video we will lie to FFmpeg that it is already BT.709. Also,
                    # because the input data is in RGB (not YUV) it is more efficient (fewer scale filter invocations)
                    # to specify the input color space as RGB and then later, if the format actually wants YUV,
                    # to convert it to BT.709 YUV via FFmpeg's -vf "scale=out_color_matrix=bt709".
                    "-color_range", "pc", "-colorspace", "rgb", "-color_primaries", "bt709",
                    "-color_trc", video_format.get("fake_trc", "iec61966-2-1"),
                    "-s", f"{dimensions[0]}x{dimensions[1]}", "-r", str(frame_rate), "-i", "-"] \
                    + loop_args

            images = map(lambda x: x.tobytes(), images)
            env=os.environ.copy()
            if  "environment" in video_format:
                env.update(video_format["environment"])

            if "pre_pass" in video_format:
                if meta_batch is not None:
                    #Performing a prepass requires keeping access to all frames.
                    #Potential solutions include keeping just output frames in
                    #memory or using 3 passes with intermediate file, but
                    #very long gifs probably shouldn't be encouraged
                    raise Exception("Formats which require a pre_pass are incompatible with Batch Manager.")
                images = [b''.join(images)]
                os.makedirs(folder_paths.get_temp_directory(), exist_ok=True)
                in_args_len = args.index("-i") + 2 # The index after ["-i", "-"]
                pre_pass_args = args[:in_args_len] + video_format['pre_pass']
                merge_filter_args(pre_pass_args)
                try:
                    subprocess.run(pre_pass_args, input=images[0], env=env,
                                   capture_output=True, check=True)
                except subprocess.CalledProcessError as e:
                    raise Exception("An error occurred in the ffmpeg prepass:\n" \
                            + e.stderr.decode(*ENCODE_ARGS))
            if "inputs_main_pass" in video_format:
                in_args_len = args.index("-i") + 2 # The index after ["-i", "-"]
                args = args[:in_args_len] + video_format['inputs_main_pass'] + args[in_args_len:]

            segment_started = time.monotonic()
            if output_process is None:
                if 'gifski_pass' in video_format:
                    format = 'image/gif'
                    output_process = gifski_process(args, dimensions, frame_rate, video_format, file_path, env)
                    audio = None
                else:
                    args += video_format['main_pass'] + bitrate_arg
                    if (video_format.get("extension", "").lower() in ("mp4", "mkv", "webm", "mov")
                            and not any(k in video_format for k in ("gifski_pass", "pre_pass", "inputs_main_pass"))):
                        # Image tensors represent square pixels; match the normalization route.
                        args += ["-vf", "setsar=1"]
                    merge_filter_args(args)
                    output_process = ffmpeg_process(args, video_format, video_metadata, file_path, env,
                                                    fail_on_error=_staging_folder is not None)
                #Proceed to first yield
                output_process.send(None)
                if meta_batch is not None:
                    meta_batch.outputs[unique_id] = (counter, output_process)

            feed_started = time.monotonic()
            for image in images:
                pbar.update(1)
                output_process.send(image)
            feed_elapsed = time.monotonic() - feed_started
            drain_started = time.monotonic()
            if meta_batch is not None:
                requeue_workflow((meta_batch.unique_id, not meta_batch.has_closed_inputs))
            if meta_batch is None or meta_batch.has_closed_inputs:
                #Close pipe and wait for termination.
                try:
                    total_frames_output = output_process.send(None)
                    output_process.send(None)
                except StopIteration:
                    pass
                if meta_batch is not None:
                    meta_batch.outputs.pop(unique_id)
                    if len(meta_batch.outputs) == 0:
                        meta_batch.reset()
            else:
                #batch is unfinished
                #TODO: Check if empty output breaks other custom nodes
                return {"ui": {"unfinished_batch": [True]}, "result": ((save_output, []),)}

            drain_elapsed = time.monotonic() - drain_started
            segment_elapsed = time.monotonic() - segment_started
            if prefix_paths:
                logger.info(f"prefix_video: fresh segment FFmpeg wall {segment_elapsed:.2f}s; "
                            f"frame preparation/feed {feed_elapsed:.2f}s and final drain {drain_elapsed:.2f}s "
                            f"(feed overlaps encoding)")
            output_files.append(file_path)


            tail_mux_elapsed = None
            audio_file_args = None
            if audio is not None and hasattr(audio, "ffmpeg_input_args"):
                audio_file_args = audio.ffmpeg_input_args()
                if audio_file_args is None:
                    audio = audio.materialize(device="cpu")
            a_waveform = None
            if audio is not None:
                try:
                    #safely check if audio produced by VHS_LoadVideo actually exists
                    a_waveform = audio['waveform']
                except:
                    pass
            if a_waveform is not None and not (prefix_paths and replace_full_audio):
                # Create audio file if input was provided
                output_file_with_audio = f"{filename}_{counter:05}-audio.{video_format['extension']}"
                output_file_with_audio_path = os.path.join(full_output_folder, output_file_with_audio)
                if "audio_pass" not in video_format:
                    logger.warn("Selected video format does not have explicit audio support")
                    video_format["audio_pass"] = ["-c:a", "libopus"]


                # FFmpeg command with audio re-encoding
                #TODO: expose audio quality options if format widgets makes it in
                #Reconsider forcing apad/shortest
                channels = audio['waveform'].size(1)
                if audio['waveform'].size(0) != 1:
                    raise ValueError('Video Combine requires one audio clip; select a batch item before muxing')
                min_audio_dur = total_frames_output / frame_rate + 1
                if video_format.get('trim_to_audio', 'False') != 'False':
                    apad = []
                else:
                    apad = ["-af", "apad=whole_dur="+str(min_audio_dur)]
                audio_input = audio_file_args or ["-ar", str(audio['sample_rate']), "-ac", str(channels),
                                                  "-f", "f32le", "-i", "-"]
                mux_args = [ffmpeg_path, "-v", "error", "-n", "-i", file_path] + audio_input + [
                            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy"] \
                            + video_format["audio_pass"] \
                            + apad + ["-shortest", output_file_with_audio_path]

                audio_data = None
                if audio_file_args is None:
                    audio_data = audio['waveform'].detach().to(device='cpu', dtype=torch.float32) \
                            .squeeze(0).transpose(0,1).numpy().tobytes()
                merge_filter_args(mux_args, '-af')
                mux_started = time.monotonic()
                try:
                    res = subprocess.run(mux_args, input=audio_data,
                                         env=env, capture_output=True, check=True)
                except subprocess.CalledProcessError as e:
                    raise Exception("An error occured in the ffmpeg subprocess:\n" \
                            + e.stderr.decode(*ENCODE_ARGS))
                if res.stderr:
                    print(res.stderr.decode(*ENCODE_ARGS), end="", file=sys.stderr)
                if prefix_paths:
                    tail_mux_elapsed = time.monotonic() - mux_started
                    logger.info(f"prefix_video: separate tail audio mux {tail_mux_elapsed:.2f}s")
                output_files.append(output_file_with_audio_path)
                #Return this file with audio to the webui.
                #It will be muted unless opened or saved with right click
                file = output_file_with_audio
            if prefix_paths:
                replacement_audio = None
                if replace_full_audio:
                    if a_waveform is None or a_waveform.size(0) != 1 or a_waveform.size(2) == 0:
                        raise ValueError("replace_full_audio requires one nonempty connected audio clip")
                    audio_input = audio_file_args or ["-ar", str(audio["sample_rate"]), "-ac",
                                                      str(a_waveform.size(1)), "-f", "f32le", "-i", "-"]
                    audio_data = None if audio_file_args else a_waveform.detach().to(
                        device="cpu", dtype=torch.float32).squeeze(0).transpose(0, 1).numpy().tobytes()
                    replacement_audio = (audio_input, audio_data)
                combined_file = f"{filename}_{counter:05}-combined.{video_format['extension']}"
                combined_path = os.path.join(full_output_folder, combined_file)
                probe_elapsed, join_elapsed, join_route = compose_prefix_video(
                    prefix_paths, output_files[-1], combined_path, video_format,
                    bitrate_arg, dimensions, frame_rate, env, replacement_audio)
                output_files.append(combined_path)
                file = combined_file
                mux_summary = f"{tail_mux_elapsed:.2f}s" if tail_mux_elapsed is not None else "not used"
                logger.info(f"prefix_video timing summary: fresh segment FFmpeg wall {segment_elapsed:.2f}s "
                            f"(frame preparation/feed {feed_elapsed:.2f}s, drain {drain_elapsed:.2f}s; "
                            f"feed overlaps encoding); separate tail audio mux {mux_summary}; "
                            f"probe/check {probe_elapsed:.2f}s; {join_route} "
                            f"with {'replacement audio' if replacement_audio else 'segment audio or no audio'} "
                            f"{join_elapsed:.2f}s (combined invocation); total {time.monotonic() - combine_started:.2f}s")
        if extra_options.get('VHS_KeepIntermediate', True) == False:
            for intermediate in output_files[1:-1]:
                if os.path.exists(intermediate):
                    os.remove(intermediate)
        preview = {
                "filename": file,
                "subfolder": subfolder,
                "type": "output" if save_output else "temp",
                "format": format,
                "frame_rate": frame_rate,
                "workflow": first_image_file,
                "fullpath": output_files[-1],
            }
        if num_frames == 1 and 'png' in format and '%03d' in file:
            preview['format'] = 'image/png'
            preview['filename'] = file.replace('%03d', '001')
        return {"ui": {"gifs": [preview]}, "result": ((save_output, output_files),)}

class LoadAudio:
    @classmethod
    def INPUT_TYPES(s):
        #Hide ffmpeg formats if ffmpeg isn't available
        return {
            "required": {
                "audio_file": ("STRING", {"default": "input/", "vhs_path_extensions": ['wav','mp3','ogg','m4a','flac','opus']}),
                },
            "optional" : {
                "seek_seconds": ("FLOAT", {"default": 0, "min": 0, "widgetType": "VHSTIMESTAMP"}),
                "duration": ("FLOAT" , {"default": 0, "min": 0, "max": 10000000, "step": 0.01, "widgetType": "VHSTIMESTAMP"}),
                          }
        }

    RETURN_TYPES = ("AUDIO", "FLOAT")
    RETURN_NAMES = ("audio", "duration")
    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢/audio"
    FUNCTION = "load_audio"
    def load_audio(self, audio_file, seek_seconds=0, duration=0):
        audio_file = strip_path(audio_file)
        if audio_file is None or validate_path(audio_file) != True:
            raise Exception("audio_file is not a valid path: " + audio_file)
        if is_url(audio_file):
            audio_file = try_download_video(audio_file) or audio_file
        #Eagerly fetch the audio since the user must be using it if the
        #node executes, unlike Load Video
        audio = get_audio(audio_file, start_time=seek_seconds, duration=duration)
        loaded_duration = audio['waveform'].size(2)/audio['sample_rate']
        return (audio, loaded_duration)

    @classmethod
    def IS_CHANGED(s, audio_file, **kwargs):
        return hash_path(audio_file)

    @classmethod
    def VALIDATE_INPUTS(s, audio_file, **kwargs):
        return validate_path(audio_file, allow_none=True)

class LoadAudioUpload:
    @classmethod
    def INPUT_TYPES(s):
        input_dir = folder_paths.get_input_directory()
        files = []
        for f in os.listdir(input_dir):
            if os.path.isfile(os.path.join(input_dir, f)):
                file_parts = f.split('.')
                if len(file_parts) > 1 and (file_parts[-1] in audio_extensions):
                    files.append(f)
        return {"required": {
                    "audio": (sorted(files),),},
                "optional": {
                    "start_time": ("FLOAT" , {"default": 0, "min": 0, "max": 10000000, "step": 0.01, "widgetType": "VHSTIMESTAMP"}),
                    "duration": ("FLOAT" , {"default": 0, "min": 0, "max": 10000000, "step": 0.01, "widgetType": "VHSTIMESTAMP"}),
                     },
                }

    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢/audio"

    RETURN_TYPES = ("AUDIO", "FLOAT")
    RETURN_NAMES = ("audio", "duration")
    FUNCTION = "load_audio"

    def load_audio(self, start_time=0, duration=0, **kwargs):
        audio_file = folder_paths.get_annotated_filepath(strip_path(kwargs['audio']))
        if audio_file is None or validate_path(audio_file) != True:
            raise Exception("audio_file is not a valid path: " + audio_file)

        audio = get_audio(audio_file, start_time, duration)
        loaded_duration = audio['waveform'].size(2)/audio['sample_rate']
        return (audio, loaded_duration)

    @classmethod
    def IS_CHANGED(s, audio, **kwargs):
        audio_file = folder_paths.get_annotated_filepath(strip_path(audio))
        return hash_path(audio_file)

    @classmethod
    def VALIDATE_INPUTS(s, audio, **kwargs):
        audio_file = folder_paths.get_annotated_filepath(strip_path(audio))
        return validate_path(audio_file, allow_none=True)
class AudioToVHSAudio:
    """Legacy method for external nodes that utilized VHS_AUDIO,
    VHS_AUDIO is deprecated as a format and should no longer be used"""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"audio": ("AUDIO",)}}
    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢/audio"

    RETURN_TYPES = ("VHS_AUDIO", )
    RETURN_NAMES = ("vhs_audio",)
    FUNCTION = "convert_audio"

    def convert_audio(self, audio):
        ar = str(audio['sample_rate'])
        ac = str(audio['waveform'].size(1))
        mux_args = [ffmpeg_path, "-f", "f32le", "-ar", ar, "-ac", ac,
                    "-i", "-", "-f", "wav", "-"]

        audio_data = audio['waveform'].squeeze(0).transpose(0,1) \
                .numpy().tobytes()
        try:
            res = subprocess.run(mux_args, input=audio_data,
                                 capture_output=True, check=True)
        except subprocess.CalledProcessError as e:
            raise Exception("An error occured in the ffmpeg subprocess:\n" \
                    + e.stderr.decode(*ENCODE_ARGS))
        if res.stderr:
            print(res.stderr.decode(*ENCODE_ARGS), end="", file=sys.stderr)
        return (lambda: res.stdout,)

class VHSAudioToAudio:
    """Legacy method for external nodes that utilized VHS_AUDIO,
    VHS_AUDIO is deprecated as a format and should no longer be used"""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"vhs_audio": ("VHS_AUDIO",)}}
    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢/audio"

    RETURN_TYPES = ("AUDIO", )
    RETURN_NAMES = ("audio",)
    FUNCTION = "convert_audio"

    def convert_audio(self, vhs_audio):
        if not vhs_audio or not vhs_audio():
            raise Exception("audio input is not valid")
        args = [ffmpeg_path, "-i", '-']
        try:
            res =  subprocess.run(args + ["-f", "f32le", "-"], input=vhs_audio(),
                                  capture_output=True, check=True)
            audio = torch.frombuffer(bytearray(res.stdout), dtype=torch.float32)
        except subprocess.CalledProcessError as e:
            raise Exception("An error occured in the ffmpeg subprocess:\n" \
                    + e.stderr.decode(*ENCODE_ARGS))
        match = re.search(', (\\d+) Hz, (\\w+), ',res.stderr.decode(*ENCODE_ARGS))
        if match:
            ar = int(match.group(1))
            #NOTE: Just throwing an error for other channel types right now
            #Will deal with issues if they come
            ac = {"mono": 1, "stereo": 2}[match.group(2)]
        else:
            ar = 44100
            ac = 2
        audio = audio.reshape((-1,ac)).transpose(0,1).unsqueeze(0)
        return ({'waveform': audio, 'sample_rate': ar},)

class PruneOutputs:
    @classmethod
    def INPUT_TYPES(s):
        return {
                "required": {
                    "filenames": ("VHS_FILENAMES",),
                    "options": (["Intermediate", "Intermediate and Utility"],)
                    }
                }

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢"
    FUNCTION = "prune_outputs"

    def prune_outputs(self, filenames, options):
        if len(filenames[1]) == 0:
            return ()
        assert(len(filenames[1]) <= 3 and len(filenames[1]) >= 2)
        delete_list = []
        if options in ["Intermediate", "Intermediate and Utility", "All"]:
            delete_list += filenames[1][1:-1]
        if options in ["Intermediate and Utility", "All"]:
            delete_list.append(filenames[1][0])
        if options in ["All"]:
            delete_list.append(filenames[1][-1])

        output_dirs = [folder_paths.get_output_directory(),
                       folder_paths.get_temp_directory()]
        for file in delete_list:
            #Check that path is actually an output directory
            if (os.path.commonpath([output_dirs[0], file]) != output_dirs[0]) \
                    and (os.path.commonpath([output_dirs[1], file]) != output_dirs[1]):
                        raise Exception("Tried to prune output from invalid directory: " + file)
            if os.path.exists(file):
                os.remove(file)
        return ()

class BatchManager:
    def __init__(self, frames_per_batch=-1):
        self.frames_per_batch = frames_per_batch
        self.inputs = {}
        self.outputs = {}
        self.unique_id = None
        self.has_closed_inputs = False
        self.total_frames = float('inf')
    def reset(self):
        self.close_inputs()
        for key in self.outputs:
            if getattr(self.outputs[key][-1], "gi_suspended", False):
                try:
                    self.outputs[key][-1].send(None)
                except StopIteration:
                    pass
        self.__init__(self.frames_per_batch)
    def has_open_inputs(self):
        return len(self.inputs) > 0
    def close_inputs(self):
        for key in self.inputs:
            if getattr(self.inputs[key][-1], "gi_suspended", False):
                try:
                    self.inputs[key][-1].send(1)
                except StopIteration:
                    pass
        self.inputs = {}

    @classmethod
    def INPUT_TYPES(s):
        return {
                "required": {
                    "frames_per_batch": ("INT", {"default": 16, "min": 1, "max": BIGMAX, "step": 1})
                    },
                "hidden": {
                    "prompt": "PROMPT",
                    "unique_id": "UNIQUE_ID"
                },
                }

    RETURN_TYPES = ("VHS_BatchManager",)
    RETURN_NAMES = ("meta_batch",)
    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢"
    FUNCTION = "update_batch"

    def update_batch(self, frames_per_batch, prompt=None, unique_id=None):
        if unique_id is not None and prompt is not None:
            requeue = prompt[unique_id]['inputs'].get('requeue', 0)
        else:
            requeue = 0
        if requeue == 0:
            self.reset()
            self.frames_per_batch = frames_per_batch
            self.unique_id = unique_id
        else:
            num_batches = (self.total_frames+self.frames_per_batch-1)//frames_per_batch
            print(f'Meta-Batch {requeue}/{num_batches}')
        #onExecuted seems to not be called unless some message is sent
        return (self,)


def _video_info_identity(video_info):
    return tuple(video_info.get(key, "") for key in ("video_path", "video_name", "video_full_name"))


def _video_info_megapixels(video_info, prefix):
    key = f"{prefix}_megapixels"
    if key in video_info:
        return video_info[key]
    return video_info[f"{prefix}_width"] * video_info[f"{prefix}_height"] / 1_000_000


class VideoInfo:
    @classmethod
    def INPUT_TYPES(s):
        return {
                "required": {
                    "video_info": ("VHS_VIDEOINFO",),
                    }
                }

    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢"

    RETURN_TYPES = ("FLOAT","INT", "FLOAT", "INT", "INT", "FLOAT","INT", "FLOAT", "INT", "INT",
                    "STRING", "STRING", "STRING", "FLOAT", "FLOAT")
    RETURN_NAMES = (
        "source_fps🟨",
        "source_frame_count🟨",
        "source_duration🟨",
        "source_width🟨",
        "source_height🟨",
        "loaded_fps🟦",
        "loaded_frame_count🟦",
        "loaded_duration🟦",
        "loaded_width🟦",
        "loaded_height🟦",
        "video_path", "video_name", "video_full_name", "source_megapixels", "loaded_megapixels",
    )
    FUNCTION = "get_video_info"

    def get_video_info(self, video_info):
        keys = ["fps", "frame_count", "duration", "width", "height"]

        source_info = []
        loaded_info = []

        for key in keys:
            source_info.append(video_info[f"source_{key}"])
            loaded_info.append(video_info[f"loaded_{key}"])

        return (*source_info, *loaded_info, *_video_info_identity(video_info),
                _video_info_megapixels(video_info, "source"), _video_info_megapixels(video_info, "loaded"))


class VideoInfoSource:
    @classmethod
    def INPUT_TYPES(s):
        return {
                "required": {
                    "video_info": ("VHS_VIDEOINFO",),
                    }
                }

    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢"

    RETURN_TYPES = ("FLOAT","INT", "FLOAT", "INT", "INT", "STRING", "STRING", "STRING", "FLOAT")
    RETURN_NAMES = (
        "fps🟨",
        "frame_count🟨",
        "duration🟨",
        "width🟨",
        "height🟨",
        "video_path", "video_name", "video_full_name", "source_megapixels",
    )
    FUNCTION = "get_video_info"

    def get_video_info(self, video_info):
        keys = ["fps", "frame_count", "duration", "width", "height"]

        source_info = []

        for key in keys:
            source_info.append(video_info[f"source_{key}"])

        return (*source_info, *_video_info_identity(video_info), _video_info_megapixels(video_info, "source"))


class VideoInfoLoaded:
    @classmethod
    def INPUT_TYPES(s):
        return {
                "required": {
                    "video_info": ("VHS_VIDEOINFO",),
                    }
                }

    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢"

    RETURN_TYPES = ("FLOAT","INT", "FLOAT", "INT", "INT", "FLOAT")
    RETURN_NAMES = (
        "fps🟦",
        "frame_count🟦",
        "duration🟦",
        "width🟦",
        "height🟦",
        "loaded_megapixels",
    )
    FUNCTION = "get_video_info"

    def get_video_info(self, video_info):
        keys = ["fps", "frame_count", "duration", "width", "height"]

        loaded_info = []

        for key in keys:
            loaded_info.append(video_info[f"loaded_{key}"])

        return (*loaded_info, _video_info_megapixels(video_info, "loaded"))

class SelectFilename:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"filenames": ("VHS_FILENAMES",), "index": ("INT", {"default": -1, "step": 1, "min": -1})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES =("Filename",)
    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢"
    FUNCTION = "select_filename"

    def select_filename(self, filenames, index):
        return (filenames[1][index],)

class Unbatch(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        template = IO.MatchType.Template("type")
        return IO.Schema(
            node_id="VHS_Unbatch",
            display_name="Unbatch 🎥🅥🅗🅢",
            category = "Video Helper Suite 🎥🅥🅗🅢",
            is_input_list = True,
            inputs=[
                IO.MatchType.Input("batched", template=template),
            ],
            outputs=[
                IO.MatchType.Output(template=template, display_name="unbatched"),
            ],
        )

    @classmethod
    async def execute(cls, batched):
        # DiskAudio uses metadata-only waveform descriptors; concatenation needs samples.
        batched = [item.materialize() if hasattr(item, 'ffmpeg_input_args') else item for item in batched]
        if isinstance(batched[0], torch.Tensor):
            return (torch.cat(batched),)
        if isinstance(batched[0], dict):
            out = batched[0].copy()
            if 'samples' in out:
                out['samples'] = torch.cat([x['samples'] for x in batched])
            if 'waveform' in out:
                out['waveform'] = torch.cat([x['waveform'] for x in batched])
            out.pop('batch_index', None)
            return (out,)
        return (functools.reduce(lambda x,y: x+y, batched),)

class SelectLatest:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"filename_prefix": ("STRING", {'default': 'output/AnimateDiff', 'vhs_path_extensions': []}),
                             "filename_postfix": ("STRING", {"placeholder": ".webm"})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES =("Filename",)
    CATEGORY = "Video Helper Suite 🎥🅥🅗🅢"
    FUNCTION = "select_latest"
    EXPERIMENTAL = True

    def select_latest(self, filename_prefix, filename_postfix):
        assert False, "Not Reachable"

NODE_CLASS_MAPPINGS = {
    "VHS_VideoCombine": VideoCombine,
    "VHS_LoadVideo": LoadVideoUpload,
    "VHS_LoadVideoPath": LoadVideoPath,
    "VHS_LoadVideoFFmpeg": LoadVideoFFmpegUpload,
    "VHS_LoadVideoFFmpegPath": LoadVideoFFmpegPath,
    "VHS_LoadImagePath": LoadImagePath,
    "VHS_LoadImages": LoadImagesFromDirectoryUpload,
    "VHS_LoadImagesPath": LoadImagesFromDirectoryPath,
    "VHS_LoadAudio": LoadAudio,
    "VHS_LoadAudioUpload": LoadAudioUpload,
    "VHS_AudioToVHSAudio": AudioToVHSAudio,
    "VHS_VHSAudioToAudio": VHSAudioToAudio,
    "VHS_PruneOutputs": PruneOutputs,
    "VHS_BatchManager": BatchManager,
    "VHS_VideoInfo": VideoInfo,
    "VHS_VideoInfoSource": VideoInfoSource,
    "VHS_VideoInfoLoaded": VideoInfoLoaded,
    "VHS_SelectFilename": SelectFilename,
    # Batched Nodes
    "VHS_VAEEncodeBatched": VAEEncodeBatched,
    "VHS_VAEDecodeBatched": VAEDecodeBatched,
    # Latent and Image nodes
    "VHS_SplitLatents": SplitLatents,
    "VHS_SplitImages": SplitImages,
    "VHS_SplitMasks": SplitMasks,
    "VHS_MergeLatents": MergeLatents,
    "VHS_MergeImages": MergeImages,
    "VHS_MergeMasks": MergeMasks,
    "VHS_GetLatentCount": GetLatentCount,
    "VHS_GetImageCount": GetImageCount,
    "VHS_GetMaskCount": GetMaskCount,
    "VHS_DuplicateLatents": RepeatLatents,
    "VHS_DuplicateImages": RepeatImages,
    "VHS_DuplicateMasks": RepeatMasks,
    "VHS_SelectEveryNthLatent": SelectEveryNthLatent,
    "VHS_SelectEveryNthImage": SelectEveryNthImage,
    "VHS_SelectEveryNthMask": SelectEveryNthMask,
    "VHS_SelectLatents": SelectLatents,
    "VHS_SelectImages": SelectImages,
    "VHS_SelectMasks": SelectMasks,
    "VHS_Unbatch": Unbatch,
    "VHS_SelectLatest": SelectLatest,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VHS_VideoCombine": "Video Combine 🎥🅥🅗🅢",
    "VHS_LoadVideo": "Load Video (Upload) 🎥🅥🅗🅢",
    "VHS_LoadVideoPath": "Load Video (Path) 🎥🅥🅗🅢",
    "VHS_LoadVideoFFmpeg": "Load Video FFmpeg (Upload) 🎥🅥🅗🅢",
    "VHS_LoadVideoFFmpegPath": "Load Video FFmpeg (Path) 🎥🅥🅗🅢",
    "VHS_LoadImagePath": "Load Image (Path) 🎥🅥🅗🅢",
    "VHS_LoadImages": "Load Images (Upload) 🎥🅥🅗🅢",
    "VHS_LoadImagesPath": "Load Images (Path) 🎥🅥🅗🅢",
    "VHS_LoadAudio": "Load Audio (Path)🎥🅥🅗🅢",
    "VHS_LoadAudioUpload": "Load Audio (Upload)🎥🅥🅗🅢",
    "VHS_AudioToVHSAudio": "Audio to legacy VHS_AUDIO🎥🅥🅗🅢",
    "VHS_VHSAudioToAudio": "Legacy VHS_AUDIO to Audio🎥🅥🅗🅢",
    "VHS_PruneOutputs": "Prune Outputs 🎥🅥🅗🅢",
    "VHS_BatchManager": "Meta Batch Manager 🎥🅥🅗🅢",
    "VHS_VideoInfo": "Video Info 🎥🅥🅗🅢",
    "VHS_VideoInfoSource": "Video Info (Source) 🎥🅥🅗🅢",
    "VHS_VideoInfoLoaded": "Video Info (Loaded) 🎥🅥🅗🅢",
    "VHS_SelectFilename": "Select Filename 🎥🅥🅗🅢",
    # Batched Nodes
    "VHS_VAEEncodeBatched": "VAE Encode Batched 🎥🅥🅗🅢",
    "VHS_VAEDecodeBatched": "VAE Decode Batched 🎥🅥🅗🅢",
    # Latent and Image nodes
    "VHS_SplitLatents": "Split Latents 🎥🅥🅗🅢",
    "VHS_SplitImages": "Split Images 🎥🅥🅗🅢",
    "VHS_SplitMasks": "Split Masks 🎥🅥🅗🅢",
    "VHS_MergeLatents": "Merge Latents 🎥🅥🅗🅢",
    "VHS_MergeImages": "Merge Images 🎥🅥🅗🅢",
    "VHS_MergeMasks": "Merge Masks 🎥🅥🅗🅢",
    "VHS_GetLatentCount": "Get Latent Count 🎥🅥🅗🅢",
    "VHS_GetImageCount": "Get Image Count 🎥🅥🅗🅢",
    "VHS_GetMaskCount": "Get Mask Count 🎥🅥🅗🅢",
    "VHS_DuplicateLatents": "Repeat Latents 🎥🅥🅗🅢",
    "VHS_DuplicateImages": "Repeat Images 🎥🅥🅗🅢",
    "VHS_DuplicateMasks": "Repeat Masks 🎥🅥🅗🅢",
    "VHS_SelectEveryNthLatent": "Select Every Nth Latent 🎥🅥🅗🅢",
    "VHS_SelectEveryNthImage": "Select Every Nth Image 🎥🅥🅗🅢",
    "VHS_SelectEveryNthMask": "Select Every Nth Mask 🎥🅥🅗🅢",
    "VHS_SelectLatents": "Select Latents 🎥🅥🅗🅢",
    "VHS_SelectImages": "Select Images 🎥🅥🅗🅢",
    "VHS_SelectMasks": "Select Masks 🎥🅥🅗🅢",
    "VHS_Unbatch":  "Unbatch 🎥🅥🅗🅢",
    "VHS_SelectLatest": "Select Latest 🎥🅥🅗🅢",
}
