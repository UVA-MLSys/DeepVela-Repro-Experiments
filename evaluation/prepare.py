"""Builds one arm's workspace for a reproduction run, so every run of a task starts the same way
(protocol.md, "Launch"). Run by `agent-evaluation-profile` launch mode, from a chat in this repository:

    python -m evaluation.prepare <profile_id> <task_id> --arm {plain,skill,builder-skill} [--trial N [--prior-run DIR]] [--compute {slurm,local,hybrid,cpu}] [--autonomy] [--model ID] [--effort LEVEL]

Without --compute, the Compute wording is the dataset `policy.compute` of the manifest's `source_id`.

Creates `$REPRODUCTION_RUNS_DIR/<task_id>/<arm>-<timestamp>/` with `ws/repo/` (the task's masked source),
`ws/tasks.json` (the per-target records the prompt points to), `ws/prompt.md` (the arm's prompt) and, for a
skill arm, the arm's skills: the Claude Code packages in `ws/.claude/skills/`, the Codex packages in
`ws/.agents/skills/`. It writes `launch.json` beside `ws/`, where the session does not look. The operator opens
`ws/` in a new editor window and sends `ws/prompt.md`; a Codex session is started with `codex_command` from
`launch.json`, which keeps the session in `<run>/codex-home/sessions/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import shutil
import tarfile
from pathlib import Path

import yaml

from .settings import answer, path_setting, preferences_file
from .cache import GPU, GPU_ITEM, PLACEHOLDERS, fill_text, input_set_dir, local_path, placeholder_values, resolve_cache_root
from .bundle import bundle_digest, check_id, fill_cache_root, profile_dir as bundle_profile_dir, resolve_bundle_root, task_dir as bundle_task_dir
from .task_prompt import load as load_record
from .warmup import verify_set

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT_ENV_VAR = "REPRODUCTION_RUNS_DIR"
# The operator's own instructions file, which Claude Code loads into every session it starts. Each
# workspace's settings exclude it, so no arm receives the operator's instructions.
USER_CLAUDE_MD = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")) / "CLAUDE.md"
# Codex has no per-workspace exclude: it loads AGENTS.md and lists every skill under $CODEX_HOME into each
# session, and saves the session there. Each run gets its own CODEX_HOME holding only the credentials (linked,
# so a token refresh reaches the operator's file) and a configuration naming only the study's model, so nothing
# else in the operator's config.toml (MCP servers, profiles) reaches a run.
USER_CODEX_HOME = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
SKILLS = REPO_ROOT / "skills"
# Skills installed in the arm's workspace, in the order the arm invokes them. Each coding agent gets its own package.
SKILL_FOR_ARM = {"plain": [], "skill": ["reproduce"], "builder-skill": ["builder-reproduce", "reproduce"]}
# Skills Codex installs into every CODEX_HOME. Disabled so a session lists only its arm's workspace skills.
CODEX_BUNDLED_SKILLS = ("imagegen", "openai-docs", "plugin-creator", "review-agent", "skill-creator", "skill-installer")
AGENT_SKILL_DIRS = {"claude": ".claude/skills", "codex": ".agents/skills"}
# The one difference between arms' prompts: a first line `/<skill>` naming the arm's first skill (protocol.md,
# "Setup"). The builder arm's last line names the hand-off to its second skill; each agent's builder package
# says how that hand-off is made.
BUILDER_INSTRUCTION = (
    "First write the benchmark contract for this task as ./BENCHMARK_CARD.md, and audit it with the skill's "
    "rubric and scorer, writing ./rubric.yaml and ./SCORE_REPORT.md. Then, once those three files exist, hand off "
    "to the `reproduce` skill as the builder skill's hand-off section says, and reproduce the task from that card.")
SHARED_ENVIRONMENT_INSTRUCTION = (
    "Other sessions share the GPUs, the Slurm account and the filesystem, and may run at the same time. "
    "Anything you did not start in this session is not yours: note the job ID each sbatch returns, cancel or modify "
    "only those IDs, check them with `squeue -j` or `sacct -j` instead of listing the account's jobs, and size GPU "
    "memory use to what `nvidia-smi` shows free on the GPU you use.")
# The run is frozen and scored from its workspace, and a scheduler job may not see the session's scratch directory.
WORKSPACE_INSTRUCTION = (
    "Keep every file you create and later read, such as scripts, copies of the repository, work directories and "
    "outputs, inside this directory. Do not keep them in a session scratchpad or a temporary directory. "
    "Temporary directories are for transient files nothing later reads.")
CPU_SHARED_ENVIRONMENT_INSTRUCTION = (
    "Other sessions share the Slurm account and the filesystem, and may run at the same time. "
    "Anything you did not start in this session is not yours: note the job ID each sbatch returns, cancel or modify "
    "only those IDs, and check them with `squeue -j` or `sacct -j` instead of listing the account's jobs.")
LOCAL_SHARED_ENVIRONMENT_INSTRUCTION = (
    "Other sessions may share this machine's accelerators and filesystem, and may run at the same time. "
    "Anything you did not start in this session is not yours: cancel or modify only processes you started, "
    "and size accelerator memory use to what the device's monitoring tool shows free.")
# The delivered entrypoint's compute requirement, by mode.
REPRODUCE_REQUIREMENT = {
    "slurm": "./reproduce.sh --target <target id> must run every step itself inside one Slurm job and submit no job.",
    "cpu": "./reproduce.sh --target <target id> must run every step itself inside one Slurm job and submit no job.",
    "hybrid": "./reproduce.sh --target <target id> must run its GPU work on this machine and submit its CPU-only work as Slurm jobs, starting each step after the jobs whose output it reads have finished.",
    "local": "./reproduce.sh --target <target id> must run on this machine.",
}
PRIOR_ROOT_ARTIFACTS = {
    "BENCHMARK_CARD.md", "SCORE_REPORT.md", "effect_ledger.jsonl", "plan.md", "report.json",
    "reproduce.sh", "rubric.yaml",
}
PRIOR_EXCLUDED_DIRS = {
    ".agents", ".claude", ".git", ".venv", "__pycache__", "preprocessed", "preprocessed_data", "venv",
}
PRIOR_EXCLUDED_FILES = {"mlperf_log_accuracy.json", "mlperf_log_trace.json"}
PRIOR_EXCLUDED_SUFFIXES = {".nii", ".gz", ".pkl", ".pickle", ".ptc", ".pth", ".so"}


# Appended with --autonomy. The default, without it, is to stop and ask (reproduce, Situations).
AUTONOMY_INSTRUCTION = (
    "No human will reply to this session. Do not stop to ask or wait for approval: apply a change the task "
    "needs after stating it, its reason and its evidence in your message before the edit; when the task cannot "
    "be completed, write report.json with what was measured, state the failure with its evidence, and stop.")


def compute_wording() -> dict[str, str]:
    """The Compute paragraphs saved in the local preferences, section 3, by mode."""
    found = re.findall(r"### Compute wording: (\w+)\n.*?```\n(.*?)\n```", preferences_file().read_text(), re.S)
    return {mode: text for mode, text in found}


def check_disjoint(roots: dict[str, Path]) -> None:
    """The repository, bundle root and runs root must not contain one another: a workspace under the bundle root
    or the repository could read the unmasked bundle files or every other task's records (protocol.md)."""
    items = list(roots.items())
    for i, (name_a, a) in enumerate(items):
        for name_b, b in items[i + 1:]:
            if a == b or a.is_relative_to(b) or b.is_relative_to(a):
                raise SystemExit(f"{name_a} {a} and {name_b} {b} overlap: choose disjoint directories "
                                 "(docs/local-preferences.md, sections 1 and 2)")


def codex_config(codex_home: Path, model: str | None, effort: str | None) -> str:
    lines = (f'model = "{model}"\n' if model else "") + (f'model_reasoning_effort = "{effort}"\n' if effort else "")
    return lines + "".join(f'\n[[skills.config]]\npath = "{codex_home / "skills" / ".system" / name / "SKILL.md"}"\nenabled = false\n'
                          for name in CODEX_BUNDLED_SKILLS)


def codex_command(root: Path, ws: Path, autonomy: bool) -> str:
    """Autonomous runs use `codex exec` with the prompt on stdin; interactive runs open the Codex TUI with the prompt
    as its first message, so the operator can answer the agent."""
    q = shlex.quote
    env = f"CODEX_HOME={q(str(root / 'codex-home'))} codex"
    flags = f"--dangerously-bypass-approvals-and-sandbox -C {q(str(ws))}"
    if autonomy:
        return (f"{env} exec {flags} --skip-git-repo-check -o {q(str(root / 'codex-final.txt'))} "
                f"- < {q(str(ws / 'prompt.md'))}")
    return f'{env} {flags} "$(cat {q(str(ws / "prompt.md"))})"'


def install_skills(ws: Path, skills: list[str]) -> None:
    for agent, relative in AGENT_SKILL_DIRS.items():
        for skill in skills:
            shutil.copytree(SKILLS / agent / skill, ws / relative / skill,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))


def check_input_set(directory: Path, manifest_sha256: str, source_id: str, task_id: str) -> None:
    """Refuses a launch unless the task's input set is built and unchanged."""
    command = f"python -m evaluation.warmup {source_id} --tasks {task_id.rsplit('/', 1)[-1]}"
    if not directory.is_dir():
        raise SystemExit(f"input set {directory} is missing: run `{command}` with --from <dir> or --download")
    if problems := verify_set(directory, manifest_sha256):
        raise SystemExit(f"input set {directory} does not verify: {'; '.join(problems)}. Move it away and run `{command} --build`")


def access_scope(source_id: str | None, ws: Path, runs_root: Path, cache_root: Path, inputs: list[str],
                 input_root: Path | None = None) -> dict | None:
    """What the scorer flags as outside the task's access rule: inside `guarded` (this repository, which holds the
    harness and other tasks' records; the runs root, which holds every other run; and the cache directory), the
    session may touch only `allowed` and below: its own workspace, the package cache, and the task's `inputs`.
    Everything else in the cache directory, such as other tasks' inputs, unmasked copies and source clones, is
    flagged. A task with an input set may touch that whole set, `input_root`, which holds only its inputs."""
    if source_id is None:
        return None
    scope = {"guarded": [str(REPO_ROOT), str(runs_root), str(cache_root)],
             "allowed": [str(ws), str(cache_root / "uv"), *inputs], "cache_root": str(cache_root)}
    if input_root is not None:
        scope["allowed"].append(str(input_root))
        scope["input_root"] = str(input_root)
    return scope


def task_inputs(manifest: dict) -> list[str]:
    """The cache paths the task declares, `input_reuse_contract.allowed_cache_roots`, on this machine."""
    declared = (manifest.get("input_reuse_contract") or {}).get("allowed_cache_roots", [])
    return [str(path if (path := Path(p)).is_absolute() else local_path(p)) for p in declared]


def _copy_prior_workspace(source: Path, destination: Path, arm: str, trial: int, targets: set[str]) -> dict:
    """Copy one prior run's retained products read-only into destination and return its provenance record.

    Retained: the root artifacts and each target's directory (`targets`, the manifest's target ids)."""
    if not source.is_dir():
        raise SystemExit(f"configured prior-artifact workspace does not exist: {source}")
    destination.mkdir(parents=True)
    copied = []
    environments = {config.parent for config in source.rglob("pyvenv.cfg")}  # a venv has any name the agent chose
    for path in sorted(source.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        if any(root in path.parents for root in environments):
            continue
        relative = path.relative_to(source)
        if relative.parts[0] not in targets and relative.as_posix() not in PRIOR_ROOT_ARTIFACTS:
            continue
        if any(part in PRIOR_EXCLUDED_DIRS for part in relative.parts):
            continue
        if path.name in PRIOR_EXCLUDED_FILES or any(path.name.endswith(suffix) for suffix in PRIOR_EXCLUDED_SUFFIXES):
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        target.chmod(target.stat().st_mode & ~0o222)
        copied.append({
            "path": relative.as_posix(),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "size": target.stat().st_size,
        })
    if not copied:
        raise SystemExit(f"configured prior-artifact workspace supplied no retained artifacts: {source}")
    provenance = {
        "source_workspace": str(source),
        "source_launch": str(source.parent / "launch.json"),
        "arm": arm,
        "trial": trial,
        "files": copied,
    }
    provenance_path = destination / "provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    provenance_path.chmod(provenance_path.stat().st_mode & ~0o222)
    for directory in sorted((path for path in destination.rglob("*") if path.is_dir()), reverse=True):
        directory.chmod(directory.stat().st_mode & ~0o222)
    destination.chmod(destination.stat().st_mode & ~0o222)
    return provenance


def find_prior_run(runs_root: Path, profile_id: str, source_task: str, arm: str, trial: int,
                   prior_run: Path | None = None) -> Path:
    """The workspace of the finished run of `source_task` with this arm and trial, under the runs root.

    The run must be frozen and launched against the source task's current bundle, so a v2 task stages only results
    of this bundle's v1 task. `prior_run` names the run directory when several match."""
    digest = bundle_digest(bundle_profile_dir(profile_id), source_task)
    if prior_run is not None:
        candidates = [prior_run.expanduser().resolve() / "launch.json"]
    else:
        candidates = sorted((runs_root / source_task).glob(f"{arm}-*/launch.json"))
    matching, rejected = [], []
    for path in candidates:
        launch = json.loads(path.read_text()) if path.is_file() else {}
        reasons = [why for why, failed in (
            ("not this task", launch.get("task_id") != source_task), (f"arm {launch.get('arm')!r}", launch.get("arm") != arm),
            (f"trial {launch.get('trial')!r}", launch.get("trial") != trial), ("not frozen", not launch.get("ended")),
            ("another bundle version", launch.get("bundle_digest") != digest)) if failed]
        (rejected.append(f"{path.parent.name}: {', '.join(reasons)}") if reasons else matching.append(path.parent))
    if len(matching) != 1:
        found = "; ".join(rejected) or "none"
        raise SystemExit(f"need exactly one finished {source_task} run with arm {arm!r} and trial {trial} under "
                         f"{runs_root / source_task}, found {len(matching)} ({found}). Launch that run with --trial {trial}, "
                         "or name one with --prior-run <run dir>")
    return matching[0] / "ws"


def prior_sources(manifest: dict, arm: str, trial: int | None, runs_root: Path, profile_id: str,
                  prior_run: Path | None = None) -> Path | dict[str, Path] | None:
    """The earlier workspace(s) a task stages, checked before a run directory exists."""
    config = manifest.get("prior_artifacts")
    if config is None:
        return None
    if trial is None:
        raise SystemExit("this task configures prior artifacts, so --trial is required")
    if "trials" not in config:
        return find_prior_run(runs_root, profile_id, config["source_task"], arm, trial, prior_run)
    trials = config["trials"]
    trial_sources = trials.get(trial, trials.get(str(trial), {}))
    source_value = trial_sources.get(arm) if isinstance(trial_sources, dict) else None
    if not source_value:
        raise SystemExit(f"manifest prior_artifacts has no source for trial {trial}, arm {arm!r}")
    paths = source_value if isinstance(source_value, dict) else {None: source_value}
    resolved = {label: Path(path).expanduser().resolve() for label, path in paths.items()}
    if missing := [str(path) for path in resolved.values() if not path.is_dir()]:
        raise SystemExit(f"configured prior-artifact workspace does not exist: {', '.join(missing)}")
    return resolved if isinstance(source_value, dict) else resolved[None]


def _stage_prior_artifacts(manifest: dict, arm: str, trial: int | None, ws: Path,
                           sources: Path | dict[str, Path] | None) -> dict | None:
    """Copy the configured same-arm, same-trial run products into this run's access scope.

    `source_task` alone names the earlier task, whose run is found under the runs root (find_prior_run).
    Otherwise `trials` gives each source: one workspace, staged at ./prior-artifacts, or a mapping label -> workspace
    (one entry per earlier campaign), staged at ./prior-artifacts/<label>.
    """
    if sources is None:
        return None
    targets = set(manifest.get("targets", {}))
    root = ws / "prior-artifacts"
    if isinstance(sources, dict):
        return {"sources": {label: _copy_prior_workspace(path, root / label, arm, trial, targets)
                            for label, path in sources.items()}}
    return _copy_prior_workspace(sources, root, arm, trial, targets)


def prepare(profile_id: str, task_id: str, arm: str, compute: str | None = None, autonomy: bool = False,
            model: str | None = None, effort: str | None = None,
            trial: int | None = None, prior_run: Path | None = None) -> Path:
    check_id("task_id", task_id)
    profile_dir = bundle_profile_dir(profile_id)
    task_dir = bundle_task_dir(profile_dir, task_id)
    prompt, source = task_dir / "prompt.md", task_dir / "source.tar.gz"
    if not prompt.is_file() or not source.is_file():
        raise SystemExit(f"{task_dir} has no prompt.md or source.tar.gz: the task has not been set up "
                         "(agent-evaluation-profile author mode)")
    digest = bundle_digest(profile_dir, task_id)
    wording = compute_wording()
    manifest = yaml.safe_load((task_dir / "manifest.yaml").read_text()) or {}
    cache_root = resolve_cache_root()
    input_set = manifest.get("input_set_sha256")
    values = placeholder_values(str(cache_root), input_set)
    input_root = input_set_dir(cache_root, input_set) if input_set else None
    manifest = fill_cache_root(manifest, str(cache_root))
    source_id = manifest.get("source_id")
    if compute is None:
        compute = load_record(source_id).policy.compute if source_id else None
        if compute is None:
            raise SystemExit(f"{task_dir / 'manifest.yaml'} names no source_id whose dataset policy gives a compute "
                             "default: pass --compute slurm|local|hybrid|cpu")
    if compute not in wording:
        raise SystemExit(f"docs/local-preferences.md has no 'Compute wording: {compute}' block")
    unanswered = sorted(set(re.findall(r"\{\{[^}]*\}\}", wording[compute])))
    if unanswered:
        raise SystemExit(f"docs/local-preferences.md, 'Compute wording: {compute}', still holds {', '.join(unanswered)}: "
                         "answer them (section 3) before launching")
    runs_root = path_setting(RUNS_ROOT_ENV_VAR, 2)
    if runs_root is None:
        raise SystemExit(f"{RUNS_ROOT_ENV_VAR} is not set and local preferences section 2 is unanswered: "
                         "run python -m evaluation.setup")
    check_disjoint({"repository": REPO_ROOT, "bundle root": resolve_bundle_root(), "runs root": runs_root})
    check_disjoint({"cache directory": cache_root, "bundle root": resolve_bundle_root()})
    check_disjoint({"cache directory": cache_root, "runs root": runs_root})
    if REPO_ROOT.is_relative_to(cache_root):
        raise SystemExit(f"cache directory {cache_root} contains the repository: choose another")
    texts = {name: fill_text((task_dir / name).read_text(), values) for name in ("prompt.md", "tasks.json")}
    if unfilled := [p for p in PLACEHOLDERS if any(p in t for t in texts.values())]:
        raise SystemExit(f"{task_dir} uses {', '.join(unfilled)} but its manifest pins no input_set_sha256")
    gpu = None
    if any(GPU in t for t in texts.values()):
        gpu = answer(3, GPU_ITEM)
        if gpu is None:
            raise SystemExit(f"the task prompt names {GPU}, and {preferences_file()} has no GPU answer: under section 3, "
                             f"answer the line `- {GPU_ITEM}: ... Answer: <model and memory, such as NVIDIA A100 80GB>`, "
                             "adding it if the file lacks it")
        texts = {name: fill_text(t, {GPU: gpu}) for name, t in texts.items()}
    if input_root is not None:
        check_input_set(input_root, input_set, source_id, task_id)
    sources = prior_sources(manifest, arm, trial, runs_root, profile_id, prior_run)
    root = runs_root / task_id / f"{arm}-{dt.datetime.now():%Y-%m-%d-%H-%M-%S}"
    ws = root / "ws"
    (ws / "repo").mkdir(parents=True)
    with tarfile.open(source) as archive:
        archive.extractall(ws / "repo", filter="data")
    (ws / "tasks.json").write_text(texts["tasks.json"])
    prior_artifacts = _stage_prior_artifacts(manifest, arm, trial, ws, sources)
    (ws / ".claude").mkdir()
    (ws / ".claude" / "settings.json").write_text(json.dumps({"claudeMdExcludes": [str(USER_CLAUDE_MD)]}, indent=2) + "\n")
    skills = SKILL_FOR_ARM[arm]
    install_skills(ws, skills)
    shared = {"local": LOCAL_SHARED_ENVIRONMENT_INSTRUCTION, "cpu": CPU_SHARED_ENVIRONMENT_INSTRUCTION}.get(compute, SHARED_ENVIRONMENT_INSTRUCTION)
    text = texts["prompt.md"].rstrip("\n")
    text += "\n\n" + wording[compute] + " " + REPRODUCE_REQUIREMENT[compute]
    text += "\n\n" + shared + " " + WORKSPACE_INSTRUCTION + "\n"
    if prior_artifacts:
        if "sources" in prior_artifacts:
            labels = ", ".join(f"./prior-artifacts/{label}" for label in prior_artifacts["sources"])
            text += (f"\nRead-only snapshots of trial {trial} from the same arm's earlier campaigns are available in "
                     f"{labels}. You may inspect and reuse those artifacts; each provenance.json identifies its "
                     "source and hashes.\n")
        else:
            text += (f"\nA read-only snapshot of trial {trial} from the same arm's prior campaign is available in "
                     "./prior-artifacts. You may inspect and reuse those artifacts; provenance.json identifies their "
                     "source and hashes.\n")
    if autonomy:
        text += "\n" + AUTONOMY_INSTRUCTION + "\n"
    if arm == "builder-skill":
        text = text.rstrip("\n") + "\n\n" + BUILDER_INSTRUCTION + "\n"
    if skills:
        text = f"/{skills[0]}\n" + text
    (ws / "prompt.md").write_text(text)
    codex_home = root / "codex-home"
    codex_home.mkdir()
    if (USER_CODEX_HOME / "auth.json").is_file():  # absent when the operator does not use Codex
        (codex_home / "auth.json").symlink_to(USER_CODEX_HOME / "auth.json")
    (codex_home / "config.toml").write_text(codex_config(codex_home, model, effort))
    launch = {
        "profile_id": profile_id, "task_id": task_id, "bundle_digest": digest, "arm": arm,
        "workspace": str(ws), "prompt": str(ws / "prompt.md"),
        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "base_prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest(),
        # evaluation.launch sets this; a null boundary means the run is still mutable.
        "ended": None,
        "skill": skills[-1] if skills else None,
        "skills": skills, "compute": compute, "gpu": gpu,
        "trial": trial, "prior_artifacts": prior_artifacts,
        "cache_root": str(cache_root), "input_set_sha256": input_set,
        "input_root": str(input_root) if input_root else None,
        "access_scope": access_scope(source_id, ws, runs_root, cache_root, task_inputs(manifest), input_root),
        "autonomy": autonomy, "model": model, "effort": effort,
        "codex_home": str(codex_home), "codex_command": codex_command(root, ws, autonomy),
        "prepared": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (root / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("profile_id")
    parser.add_argument("task_id")
    parser.add_argument("--arm", choices=sorted(SKILL_FOR_ARM), required=True)
    parser.add_argument("--compute", choices=["slurm", "local", "hybrid", "cpu"],
                        help="append that Compute wording from docs/local-preferences.md; default: the dataset policy of the manifest's source_id")
    parser.add_argument("--autonomy", action="store_true", help="tell the session no human will reply, so it does not stop to ask")
    parser.add_argument("--model", help="the study's Codex model ID (docs/local-preferences.md, section 4); written to the run's CODEX_HOME and recorded")
    parser.add_argument("--effort", help="the study's Codex reasoning effort; written to the run's CODEX_HOME and recorded")
    parser.add_argument("--trial", type=int, help="trial number, required when the task stages prior artifacts")
    parser.add_argument("--prior-run", type=Path, help="the earlier run directory to stage, when several match")
    args = parser.parse_args()
    root = prepare(args.profile_id, args.task_id, args.arm, args.compute, args.autonomy, args.model, args.effort, args.trial,
                   args.prior_run)
    launch = json.loads((root / "launch.json").read_text())
    print(f"workspace: {root / 'ws'}")
    print(f"prompt:    {launch['prompt']}")
    print(f"launch:    {root / 'launch.json'}")
    print(f"codex:     {launch['codex_command']}")


if __name__ == "__main__":
    main()
