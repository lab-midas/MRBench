"""Install one MRBench model and prepare its cine configuration on Linux x86-64."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen


REPO = Path(__file__).resolve().parents[1]
PYTHON = {
    "core": "3.10.20",
    "ram": "3.10.20",
    "ram-official": "3.10.20",
    "sdum": "3.12.14",
    "cardiomm": "3.8.20",
}
RUNTIME = {
    "ram": "CMRBENCH_RAM_DEEPINV_PYTHON",
    "ram-official": "CMRBENCH_RAM_OFFICIAL_PYTHON",
    "sdum": "CMRBENCH_SDUM_PYTHON",
    "cardiomm": "CMRBENCH_CARDIOMM_PYTHON",
}
CLIP_FILES = {
    "config.json": "eaf1c9089a8553c913d27ea66407f8bfc2be9989c80c9f331ddb3d63d4c5e8ad",
    "vocab.json": "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69",
    "merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "tokenizer_config.json": "3f74b6a4d97fee70b3b96921a687fc5e3f2fb583f5f81e7c178c0c22281beade",
    "special_tokens_map.json": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
    "tokenizer.json": "a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4",
    "pytorch_model.bin": "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0",
}


def run(*args, **kwargs):
    return subprocess.run([str(x) for x in args], check=True, **kwargs)


def output(*args):
    return run(*args, text=True, stdout=subprocess.PIPE).stdout.strip()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def asset(repository, revision, filename, digest, directory):
    path = directory / filename
    if path.is_file() and sha256(path) == digest:
        return path
    url = f"https://huggingface.co/{repository}/resolve/{revision}/{filename}"
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repository}/{filename}", flush=True)
    with tempfile.TemporaryDirectory(dir=directory) as work:
        candidate = Path(work) / filename
        with urlopen(url, timeout=120) as response, candidate.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        if sha256(candidate) != digest:
            raise ValueError(f"SHA-256 mismatch for {repository}/{filename}")
        candidate.replace(path)
    return path


def checkout(url, revision, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as work:
            clone = Path(work) / "source"
            run("git", "init", "--quiet", clone)
            run("git", "-C", clone, "fetch", "--quiet", "--depth=1", url, revision)
            run("git", "-C", clone, "checkout", "--quiet", "--detach", "FETCH_HEAD")
            clone.rename(path)
    if output("git", "-C", path, "rev-parse", "HEAD") != revision:
        raise ValueError(f"Different source revision at {path}")
    if output("git", "-C", path, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Upstream checkout has modified tracked files at {path}")
    return path


def environment(root, model):
    prefix = root / "envs" / model
    python = prefix / "bin/python"
    uv = (sys.executable, "-m", "uv")
    if not python.is_file():
        run(*uv, "venv", "--managed-python", "--python", PYTHON[model], prefix)
    if (
        output(python, "-c", "import platform; print(platform.python_version())")
        != PYTHON[model]
    ):
        raise ValueError(f"Unexpected Python version in {prefix}")
    lock = REPO / "configs/environments" / (model + ".txt")
    run(*uv, "pip", "sync", "--python", python, lock)
    run(*uv, "pip", "check", "--python", python)
    # The legacy CardioMM interpreter imports the checkout without installing Core.
    site = Path(
        output(python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))")
    )
    (site / "mrbench_checkout.pth").write_text(str(REPO) + "\n", encoding="utf-8")
    module = "cmrbench.evaluate" if model == "core" else "cmrbench.reconstruct"
    run(python, "-I", "-m", module, "--help", stdout=subprocess.DEVNULL)
    return python


def configure_assets(root, model, variant, checkpoint):
    from cmrbench.models.adapters import cardiomm, ram, sdum

    overrides = {}
    if model.startswith("ram"):
        weights = asset(
            ram.CHECKPOINT_REPOSITORY,
            "22d104bbd35e441ef26c730d8cfaf0c2e0d2f9b4",
            ram.CHECKPOINT_FILENAME,
            ram.CHECKPOINT_SHA256,
            root / "torch/hub/checkpoints",
        )
        if model == "ram-official":
            source = checkout(ram.RAM_REPOSITORY, ram.RAM_COMMIT, root / "source/ram")
            overrides.update(ram_source_root=str(source), checkpoint=str(weights))
    elif model == "sdum":
        spec = sdum.sdum_variant_spec(variant)
        source = checkout(
            "https://github.com/NVIDIA-Medtech/NV-Raw2insights-MRI",
            sdum.SDUM_COMMIT,
            root / "source/sdum",
        )
        weights = asset(
            "nvidia/NV-Raw2insights-MRI",
            "38860e9a6153d857b55439b3d3fd55f850eccdcd",
            spec.model_variant + ".pt",
            spec.checkpoint_sha256,
            root / "weights/sdum",
        )
        config = source / "configs" / spec.config_name
        if not config.is_file():
            raise FileNotFoundError(config)
        overrides.update(
            sdum_source_root=str(source), checkpoint=str(weights), config=str(config)
        )
    else:
        source = checkout(
            "https://github.com/wangziblake/CardioMM_MMCMR-427K",
            cardiomm.CARDIOMM_COMMIT,
            root / "source/cardiomm",
        )
        clip = source / "clip-vit-base-patch16"
        for filename, digest in CLIP_FILES.items():
            asset(
                "openai/clip-vit-base-patch16",
                "57c216476eefef5ab752ec549e440a49ae4ae5f3",
                filename,
                digest,
                clip,
            )
        overrides.update(source_root=str(source), clip_dir=str(clip))
        if checkpoint:
            overrides["checkpoint"] = str(checkpoint)
    return overrides


def probe(model, variant, settings):
    """Run inside the newly installed interpreter, with upstream sources on disk."""
    import torch

    if model.startswith("ram"):
        from cmrbench.models.adapters.ram import RAMAdapter

        RAMAdapter(
            implementation="deepinv" if model == "ram" else "official_github",
            device="cpu",
            **settings,
        ).load()
    elif model == "sdum":
        from cmrbench.models.adapters.sdum import _DefaultSDUMRuntime

        runtime = _DefaultSDUMRuntime(device="cuda", variant=variant, **settings)
        runtime._import_released_symbols(Path(settings["sdum_source_root"]) / "scripts")
    else:
        from cmrbench.models.adapters.cardiomm import _import_official_modules
        from transformers import AutoModel, AutoTokenizer

        _import_official_modules(
            Path(settings["source_root"]) / "CardioMM_reconstruction"
        )
        AutoTokenizer.from_pretrained(settings["clip_dir"], local_files_only=True)
        AutoModel.from_pretrained(settings["clip_dir"], local_files_only=True)
    cuda = torch.cuda.is_available()
    print(f"Runtime imports verified. CUDA available: {cuda}.")
    if model == "sdum" and cuda:
        print(f"CUDA BF16 supported: {torch.cuda.is_bf16_supported()}.")


def verify_model(root, python, model, variant, settings):
    # The private checkpoint is only referenced in the user's local model YAML.
    public_settings = dict(settings)
    if model == "cardiomm":
        public_settings.pop("checkpoint", None)
    env = dict(os.environ, TORCH_HOME=str(root / "torch"))
    run(
        python,
        "-I",
        "-X",
        f"pycache_prefix={root / 'pycache'}",
        "-c",
        "import json, runpy, sys; runpy.run_path(sys.argv[1])['probe']("
        "sys.argv[2], sys.argv[3], json.loads(sys.argv[4]))",
        __file__,
        model,
        variant,
        json.dumps(public_settings),
        env=env,
    )


def write_text(path, value):
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(value)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def write_profile(root, model, variant, python, evaluation_python, overrides):
    import yaml

    profile = root / (f"sdum-{variant}" if model == "sdum" else model)
    profile.mkdir(exist_ok=True)
    env = {
        RUNTIME[model]: str(python),
        "CMRBENCH_EVALUATION_PYTHON": str(evaluation_python),
    }
    if model == "cardiomm":
        # The upstream checkout tracks Python 3.8 bytecode alongside its sources.
        env["PYTHONPYCACHEPREFIX"] = str(root / "pycache")
    if model.startswith("ram"):
        env["TORCH_HOME"] = str(root / "torch")
    write_text(
        profile / "activate.sh",
        "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items()),
    )
    if model == "cardiomm" and "checkpoint" not in overrides:
        print(
            "CardioMM public components installed. To generate a run configuration, "
            "repeat setup with --checkpoint pointing to your authorized local file."
        )
        return
    template = {
        "ram": "ram_deepinv",
        "ram-official": "ram",
        "sdum": f"sdum_{variant}",
        "cardiomm": "cardiomm",
    }[model]
    settings = yaml.safe_load(
        (REPO / "configs/models" / (template + ".yaml")).read_text()
    )
    settings["parameters"].update(overrides)
    model_path = profile / "model.yaml"
    write_text(
        model_path,
        yaml.safe_dump(
            {"name": settings["name"], "parameters": settings["parameters"]},
            sort_keys=False,
        ),
    )
    demo = yaml.safe_load(
        (REPO / "examples" / f"cine_{settings['name']}.yaml").read_text()
    )
    demo["model"] = {"config": str(model_path)}
    demo["output"]["root"] = f"outputs/cine_{profile.name}"
    write_text(profile / "cine.yaml", yaml.safe_dump(demo, sort_keys=False))
    print(f"source {shlex.quote(str(profile / 'activate.sh'))}")
    print(
        f"python -m cmrbench.run_experiment --config {shlex.quote(str(profile / 'cine.yaml'))}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=RUNTIME)
    parser.add_argument(
        "--variant",
        choices=("small", "base", "large"),
        help="SDUM size (default: base)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="already authorized local CardioMM reconstruction weights",
    )
    args = parser.parse_args(argv)
    if args.variant and args.model != "sdum":
        parser.error("--variant applies to SDUM")
    if args.checkpoint:
        from cmrbench.models.adapters.cardiomm import CHECKPOINT_FILENAME

        if (
            args.model != "cardiomm"
            or args.checkpoint.name != CHECKPOINT_FILENAME
            or not args.checkpoint.is_file()
        ):
            parser.error(
                "--checkpoint requires an existing authorized CardioMM file named epochbest.ckpt"
            )
        args.checkpoint = args.checkpoint.absolute()
    if sys.platform != "linux" or platform.machine() != "x86_64":
        parser.error("these pinned model environments target Linux x86-64")
    if not importlib.util.find_spec("uv") or not importlib.util.find_spec("yaml"):
        parser.error(
            'install Core and the setup extra first: python -m pip install ".[setup]"'
        )
    import fcntl

    root = REPO / ".mrbench"
    root.mkdir(mode=0o700, exist_ok=True)
    with (root / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluation_python = environment(root, "core")
        python = environment(root, args.model)
        variant = args.variant or "base"
        overrides = configure_assets(root, args.model, variant, args.checkpoint)
        verify_model(root, python, args.model, variant, overrides)
        write_profile(root, args.model, variant, python, evaluation_python, overrides)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Setup failed: {error}")
