"""Small helpers for attaching git state to experiment outputs."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def run_git_command(
    args: list[str],
    cwd: Path,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run git commands with consistent capture/check semantics."""
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=check,
        capture_output=True,
        text=True,
    )


def python_git_pathspecs() -> list[str]:
    """Limit auto-commit snapshots to project Python files only."""
    return ["*.py", ":(glob)**/*.py"]


def collect_git_state(auto_commit: bool = False) -> dict:
    """Capture repo status and optionally snapshot Python changes before a run."""
    git_state = {
        "available": False,
        "repo_root": None,
        "branch": None,
        "commit": None,
        "is_dirty": None,
        "status": None,
        "auto_commit_enabled": auto_commit,
        "auto_commit_created": False,
        "auto_commit_message": None,
        "error": None,
    }

    start_dir = Path(__file__).resolve().parent.parent
    try:
        repo_root_result = run_git_command(["rev-parse", "--show-toplevel"], cwd=start_dir)
        repo_root = Path(repo_root_result.stdout.strip())
    except FileNotFoundError:
        git_state["error"] = "git executable not found."
        return git_state
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or exc.stdout or str(exc)).strip()
        git_state["error"] = f"Failed to locate git repository: {stderr}"
        return git_state

    git_state["available"] = True
    git_state["repo_root"] = str(repo_root)

    try:
        porcelain_before = run_git_command(
            ["status", "--porcelain", "--untracked-files=all"],
            cwd=repo_root,
        ).stdout.strip()
        python_porcelain_before = run_git_command(
            ["status", "--porcelain", "--untracked-files=all", "--", *python_git_pathspecs()],
            cwd=repo_root,
        ).stdout.strip()
        git_state["status"] = run_git_command(
            ["status", "--short", "--branch", "--untracked-files=all"],
            cwd=repo_root,
        ).stdout.strip() or None
        git_state["is_dirty"] = bool(porcelain_before)

        if auto_commit and python_porcelain_before:
            user_name = run_git_command(["config", "user.name"], cwd=repo_root, check=False).stdout.strip()
            user_email = run_git_command(["config", "user.email"], cwd=repo_root, check=False).stdout.strip()
            if not user_name or not user_email:
                raise RuntimeError("git user.name and user.email must be configured for --wandb-auto-commit.")
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            commit_message = f"wandb: python snapshot before run {timestamp}"
            pathspecs = python_git_pathspecs()
            run_git_command(["add", "-A", "--", *pathspecs], cwd=repo_root)
            run_git_command(["commit", "--only", "-m", commit_message, "--", *pathspecs], cwd=repo_root)
            git_state["auto_commit_created"] = True
            git_state["auto_commit_message"] = commit_message

        git_state["branch"] = run_git_command(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root).stdout.strip()
        git_state["commit"] = run_git_command(["rev-parse", "HEAD"], cwd=repo_root).stdout.strip()
        git_state["status"] = run_git_command(
            ["status", "--short", "--branch", "--untracked-files=all"],
            cwd=repo_root,
        ).stdout.strip() or None
        git_state["is_dirty"] = bool(
            run_git_command(["status", "--porcelain", "--untracked-files=all"], cwd=repo_root).stdout.strip()
        )
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or exc.stdout or str(exc)).strip()
        git_state["error"] = f"Failed to inspect git state: {stderr}"
    except RuntimeError as exc:
        git_state["error"] = str(exc)

    return git_state


def write_git_state(save_dir: str, git_state: dict) -> None:
    """Persist git metadata next to checkpoints for later experiment inspection."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    with (save_path / "git_state.json").open("w", encoding="utf-8") as handle:
        json.dump(git_state, handle, indent=2)
