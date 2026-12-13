"""Link a task-local backend with the FastWAM probe operator using board build objects."""

import shlex
import subprocess
import sys
from pathlib import Path


def command(ninja, build, target):
    output = subprocess.check_output([ninja, "-C", str(build), "-t", "commands", target], text=True)
    return shlex.split(output.splitlines()[-1])


def main():
    environment = Path(sys.argv[1]).resolve()
    build = Path(sys.argv[2]).resolve()
    directory = Path(__file__).resolve().parent
    native_package = directory / "shadow/rpu_backend"
    native_package.mkdir(parents=True, exist_ok=True)
    installed = environment / "lib/python3.12/site-packages/rpu_backend"
    for source in installed.iterdir():
        target = native_package / source.name
        if source.name != "rpu_backend.so" and not target.is_symlink():
            target.symlink_to(source, target_is_directory=source.is_dir())

    ninja = str(environment / "bin/ninja")
    objects = []
    for source_name in ("stable_linear.cpp", "native_action_ops.cpp", "native_vae_ops.cpp"):
        source = directory / source_name
        if not source.is_file():
            continue
        graph_object = source.with_suffix(".o")
        compiler = command(ninja, build, "src/CMakeFiles/rpu_backend.dir/ops/rpu_linear.cpp.o")
        for flag, path in (("-MF", graph_object.with_suffix(".d")), ("-MT", graph_object),
                           ("-o", graph_object), ("-c", source)):
            if flag in compiler:
                compiler[compiler.index(flag) + 1] = str(path)
        subprocess.run(compiler, cwd=build, check=True)
        objects.append(str(graph_object))

    linker = command(ninja, build, "rpu_backend/rpu_backend.so")
    if linker[:2] != [":", "&&"] or linker[-2:] != ["&&", ":"]:
        raise ValueError("Unexpected original CMake link command")
    linker = linker[2:-2]
    target_index = linker.index("-o") + 1
    output = native_package / "rpu_backend.so"
    temporary = output.with_suffix(".new")
    linker[target_index] = str(temporary)
    linker[target_index + 1:target_index + 1] = objects
    subprocess.run(linker, cwd=build, check=True)
    temporary.replace(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
