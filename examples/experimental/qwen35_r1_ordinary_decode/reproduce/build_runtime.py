"""Build the experimental Base M=1 runtime beside an existing Ninja Release build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shlex
import shutil
import subprocess

HERE = Path(__file__).resolve().parent


def source_overlay(source, output):
    overlay = output / "source"
    paths = {}
    for line in (HERE / "source-files.sha256").read_text().splitlines():
        expected, name = line.split()
        original = source / name
        data = original.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"base source revision does not match for {name}")
        target = overlay / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        paths[original.name] = target
    subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(HERE / "m1_runtime.patch")],
        cwd=overlay,
        check=True,
    )
    return overlay, paths


def get_commands(build):
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    ninja = next(line.split("=", 1)[1] for line in cache if line.startswith("CMAKE_MAKE_PROGRAM:"))
    return subprocess.check_output(
        [ninja, "-t", "commands", "rpu_backend"], cwd=build, text=True).splitlines()


def split_link(command):
    tokens = shlex.split(command.removeprefix(": && ").removesuffix(" && :"))
    if any(x in {"&&", "||", ";"} for x in tokens):
        raise ValueError("expected a single Ninja linker command")
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "build", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    source, build, output = (path.resolve() for path in (args.source, args.build, args.output))
    output.mkdir(parents=True, exist_ok=False)
    overlay, paths = source_overlay(source, output)
    commands = get_commands(build)
    # Compile each host translation unit using its actual existing Ninja rule.
    replacements = {}
    tasks = []

    def compile_unit(command, path, target):
        args = shlex.split(command)
        for flag, value in (("-MT", target), ("-MF", target.with_suffix(".d")),
                            ("-o", target), ("-c", path)):
            args[args.index(flag) + 1] = str(value)
        # The experimental model layout is also read by the replay unit.
        args[1:1] = ["-I" + str(overlay / "src/fused")]
        subprocess.run(args, cwd=build, check=True)

    for filename, path in paths.items():
        if path.suffix != ".cpp":
            continue
        command, = (line for line in commands if line.endswith("/" + filename) and " -c " in line)
        target = output / (filename + ".o")
        tasks.append((command, path, target))
        replacements[filename + ".o"] = str(target)
        if filename == "rpu_qwen3_5_model.cpp":
            head = output / "host_scan.cpp"
            shutil.copyfile(HERE / "host_scan.cpp", head)
            shutil.copyfile(HERE / "head_scan.h", output / "head_scan.h")
            tasks.append((command, head, output / "host_scan.o"))

    link_command, = (line for line in commands if " -shared " in line and "rpu_backend.so" in line)
    link = split_link(link_command)
    object_names = {Path(token).name for token in link if token.endswith(".o")}
    if not replacements.keys() <= object_names:
        raise ValueError("missing experimental units in the base link command")
    if any(not (build / token).is_file() for token in link if token.endswith(".o")):
        raise ValueError("build the base rpu_backend target before building the experiment")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda task: compile_unit(*task), tasks))

    link = [replacements.get(Path(token).name, token) for token in link]
    target = output / "rpu_backend.so"
    link[link.index("-o") + 1] = str(target)
    link.append(str(output / "host_scan.o"))
    subprocess.run(link, cwd=build, check=True)
    print(target)


if __name__ == "__main__":
    main()
