"""Run the unchanged official FL2VA entry and keep each case's evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

ENTRY = Path(__file__).resolve().parents[1]
GENERATOR_SHA256 = "ca54a18a73a7d760d644ca4eb2c3b20678f88dfdbcfa26a62dcd3de617b31af4"
COMPARE_SHA256 = "e143c28e4b3acb885662e0aa238aa00ca17cbcc82077f465f2ce57d0f1225590"
DISPATCH_PREFIX = "[NineToothed] "


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def write_target(path, workspace):
    path = Path(path).resolve()
    if path == workspace.parent or not path.is_relative_to(workspace.parent):
        raise ValueError(f"Output escaped the web workspace and its parent: {path}")
    return path


def official_script(work, name, digest):
    path = work / "src/InfiniLM/examples" / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected official script revision: {path}")
    return path


def option_value(arguments, name):
    for index in reversed(range(len(arguments))):
        value = arguments[index]
        if value == name:
            if index + 1 == len(arguments):
                raise ValueError(f"Missing value for {name}")
            return arguments[index + 1]
        if value.startswith(name + "="):
            return value.split("=", 1)[1]
    return None


def generation_arguments(mode, provided, output, workspace):
    path = write_target(option_value(provided, "--output") or output / (
        "reference_fl2va.mp4" if mode == "reference" else "infinilm_fl2va.mp4"), workspace)
    if path.exists():
        raise FileExistsError(f"Output video already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    defaults = {
        "--text": "A dog falls asleep",
        "--first-frame": ENTRY / "assets/ss5_fl2va_template_first_frame.png",
        "--model-path": Path(os.environ.get("IFAB_SHARED_MODELS", "/public/home/aclsylqidf/shared"))
        / "MiniMax-H3/diffusers",
        "--output": path,
    }
    arguments = [f"{name}={value}" for name, value in defaults.items()
                 if option_value(provided, name) is None] + provided
    if mode == "reference" and "--legacy" not in arguments:
        arguments.append("--legacy")
    return arguments, path


def sample_vram(device_ids, output, stop, peaks):
    with (output / "vram.jsonl").open("w", encoding="utf-8") as log:
        try:
            tool = shutil.which("rocm-smi")
            if tool is None:
                raise ValueError("rocm-smi is unavailable")
            command = [tool, "--showmeminfo", "vram", "-d", *device_ids, "--json"]
            while not stop.is_set():
                raw = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=5)
                boards = json.loads(raw)
                for board, fields in boards.items():
                    if not isinstance(fields, dict):
                        continue
                    for key, value in fields.items():
                        if "used" in key.lower() and "vram" in key.lower():
                            peaks[board] = max(peaks.get(board, 0), int(value))
                log.write(json.dumps({"time": time.time(), "devices": boards}) + "\n")
                log.flush()
                stop.wait(1)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            log.write(json.dumps({"error": str(error)}) + "\n")


def launch(command, output, mode, vram_devices):
    started = time.perf_counter()
    env = dict(os.environ, SS5_NT_REPORT="1") if mode == "native" else os.environ
    stop, peaks = threading.Event(), {}
    sampler = threading.Thread(target=sample_vram, args=(vram_devices, output, stop, peaks)) if vram_devices else None
    dispatch = None
    with (output / "run.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   env=env, text=True, encoding="utf-8", errors="replace")
        if sampler is not None:
            sampler.start()
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                if line.startswith(DISPATCH_PREFIX + "{"):
                    dispatch = json.loads(line[len(DISPATCH_PREFIX):])
            status = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        finally:
            process.stdout.close()
            stop.set()
            if sampler is not None:
                sampler.join()
    result = {"exit_code": status, "worker_seconds": time.perf_counter() - started}
    if dispatch is not None:
        result["dispatch"] = dispatch
    if peaks:
        result["sampled_peak_vram_bytes"] = peaks
    return result


def media_info(path):
    import av

    with av.open(str(path)) as container:
        video = container.streams.video[0]
        frames = video.frames
        first = next(container.decode(video=0))
        info = {"width": first.width, "height": first.height, "frames": frames,
                "fps": str(video.average_rate), "video_codec": video.codec_context.name}
    with av.open(str(path)) as container:
        audio = container.streams.audio[0]
        first = next(container.decode(audio=0))
        info.update(audio_codec=audio.codec_context.name, audio_rate=first.sample_rate)
    return info


def run_case(mode, work, output, arguments, workspace, reference, native, vram_devices):
    output.mkdir(parents=True, exist_ok=False)
    result = {"mode": mode, "official_arguments": arguments}
    try:
        video = None
        if mode == "compare":
            script = official_script(work, "minimax_h3_compare.py", COMPARE_SHA256)
            args = ["--tasks=fl2va", f"--output-dir={output}",
                    f"--reference-fl2va-video={reference.resolve(strict=True)}",
                    f"--infinilm-fl2va-video={native.resolve(strict=True)}", *arguments]
        else:
            script = official_script(work, "minimax_h3.py", GENERATOR_SHA256)
            flags, video = generation_arguments(mode, arguments, output, workspace)
            args = ["fl2va", *flags]
        result.update(official_arguments=args,
                      source_lock=json.loads((work / "source-lock.json").read_bytes()))
        write_json(output / "arguments.json", result)
        result.update(launch([sys.executable, "-B", "-u", str(script), *args], output, mode, vram_devices))
        if video is not None:
            result["video"] = str(video)
            if result["exit_code"] == 0:
                try:
                    result["media"] = media_info(video)
                except Exception as error:
                    raise ValueError(f"Could not decode video and audio: {error}") from error
    except (OSError, ValueError) as error:
        result.update(exit_code=result.get("exit_code") or 1, error=str(error))
        print(error, file=sys.stderr, flush=True)
    write_json(output / "result.json", result)
    return result


def batch_cases(path):
    cases = json.loads(path.read_bytes())
    names = set()
    if not isinstance(cases, list) or not cases:
        raise ValueError("Case list must be a nonempty JSON array")
    for case in cases:
        name = case.get("name") if isinstance(case, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) or name in names:
            raise ValueError(f"Invalid or duplicate case name: {name!r}")
        if not isinstance(case.get("args"), list) or any(not isinstance(arg, str) for arg in case["args"]):
            raise ValueError(f"Case {name} needs an array of FL2VA arguments")
        names.add(name)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("reference", "native", "compare", "batch"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--reference-video", type=Path)
    parser.add_argument("--native-video", type=Path)
    parser.add_argument("--vram-devices", type=int, nargs="+", metavar="SMI_ID",
                        help="Sample these allocated physical device indices with rocm-smi")
    args, official = parser.parse_known_args()
    if official[:1] == ["--"]:
        official = official[1:]
    if args.mode == "compare" and (args.reference_video is None or args.native_video is None):
        parser.error("compare requires --reference-video and --native-video")
    if args.mode == "batch" and args.cases is None:
        parser.error("batch requires --cases")
    work = Path(os.environ["SS5_OPT_WORK"]).resolve(strict=True)
    workspace = Path(os.environ["IFAB_WORKSPACE_ROOT"]).resolve(strict=True)
    if not (work / ".built").is_file():
        parser.error("Run build.sh first")
    output = write_target(args.output_dir or work / "results" / args.mode, workspace)
    vram_devices = [str(device) for device in args.vram_devices or []]
    if args.mode == "batch":
        cases = batch_cases(args.cases)
        output.mkdir(parents=True, exist_ok=False)
        results = {}
        for case in cases:
            name = case["name"]
            results[name] = run_case("native", work, output / name, official + case["args"],
                                     workspace, None, None, vram_devices)
            write_json(output / "batch.json", results)
        return int(any(result["exit_code"] for result in results.values()))
    result = run_case(args.mode, work, output, official, workspace,
                      args.reference_video, args.native_video, vram_devices)
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
