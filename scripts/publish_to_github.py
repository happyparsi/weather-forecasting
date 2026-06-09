#!/usr/bin/env python3
"""
Weather Forecasting System — GitHub Auto-Publisher.

Initialises a git repository, creates a GitHub repo (if it doesn't exist),
commits all project files, and pushes to the remote.

Usage
-----
    # Set GITHUB_TOKEN env var first:
    export GITHUB_TOKEN=ghp_your_token_here

    python scripts/publish_to_github.py
    python scripts/publish_to_github.py --repo-name weather-forecasting
    python scripts/publish_to_github.py --private --description "My weather project"
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.logger import get_logger

log = get_logger("weather.github")


# ═══════════════════════════════════════════════════════════════════════════════
#  Git Helpers
# ═══════════════════════════════════════════════════════════════════════════════
def _run_git(args: list, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    """Run a git command, capturing output."""
    result = subprocess.run(
        ["git"] + args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    return result


def _git_is_initialised() -> bool:
    result = _run_git(["rev-parse", "--is-inside-work-tree"])
    return result.returncode == 0


def init_git_repo() -> None:
    if not _git_is_initialised():
        _run_git(["init", "-b", "main"])
        log.info("Initialised git repository.")
    else:
        log.info("Git repository already initialised.")


def configure_git_user(name: str = "Weather Bot", email: str = "weather@forecast.ai") -> None:
    _run_git(["config", "user.name", name])
    _run_git(["config", "user.email", email])


def stage_and_commit(message: str = "Initial commit: Weather Forecasting System") -> bool:
    """Stage all files and create a commit."""
    _run_git(["add", "-A"])
    result = _run_git(["commit", "-m", message])
    if result.returncode == 0:
        log.info(f"Committed: {message}")
        return True
    elif "nothing to commit" in result.stdout + result.stderr:
        log.info("Nothing new to commit.")
        return True
    else:
        log.error(f"Commit failed: {result.stderr}")
        return False


def set_remote(url: str) -> None:
    # Remove existing remote if present
    _run_git(["remote", "remove", "origin"])
    result = _run_git(["remote", "add", "origin", url])
    if result.returncode == 0:
        log.info(f"Remote set: {url}")
    else:
        log.error(f"Failed to set remote: {result.stderr}")


def push(branch: str = "main", force: bool = False) -> bool:
    args = ["push", "-u", "origin", branch]
    if force:
        args.append("--force")
    result = _run_git(args)
    if result.returncode == 0:
        log.info(f"Pushed to branch: {branch}")
        return True
    else:
        log.error(f"Push failed: {result.stderr}")
        return False


# ═══════════════════════════════════════════════════════════════════════════════
#  GitHub API
# ═══════════════════════════════════════════════════════════════════════════════
def create_github_repo(
    token: str,
    repo_name: str,
    description: str,
    private: bool = False,
) -> str:
    """
    Create a GitHub repository and return its clone URL.
    Returns existing URL if repo already exists.
    """
    try:
        from github import Github, GithubException
    except ImportError:
        log.error("PyGithub not installed: pip install PyGithub")
        sys.exit(1)

    g = Github(token)
    user = g.get_user()
    username = user.login
    log.info(f"Authenticated as: {username}")

    # Check if repo exists
    try:
        repo = user.get_repo(repo_name)
        log.info(f"Repository already exists: {repo.html_url}")
        return repo.clone_url.replace("https://", f"https://{token}@")
    except GithubException:
        pass

    # Create new repo
    try:
        repo = user.create_repo(
            name=repo_name,
            description=description,
            private=private,
            auto_init=False,
            gitignore_template=None,
            license_template=None,
        )
        log.info(f"Created repository: {repo.html_url}")
        return repo.clone_url.replace("https://", f"https://{token}@")
    except GithubException as e:
        log.error(f"Failed to create repository: {e}")
        sys.exit(1)


def update_github_description(token: str, repo_name: str, description: str) -> None:
    """Update topics and description on an existing repo."""
    try:
        from github import Github
        g = Github(token)
        user = g.get_user()
        repo = user.get_repo(repo_name)
        repo.edit(
            description=description,
            topics=["weather-forecasting", "machine-learning", "deep-learning",
                    "lstm", "xgboost", "time-series", "python", "mlops"],
        )
        log.info("GitHub repository description and topics updated.")
    except Exception as e:
        log.warning(f"Could not update repo metadata: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Publisher
# ═══════════════════════════════════════════════════════════════════════════════
def publish(
    repo_name: str = "weather-forecasting",
    description: str = "Research-grade weather forecasting with 21 ML/DL models, ensembles, and MLOps",
    private: bool = False,
    branch: str = "main",
    force: bool = False,
    commit_message: str = "Weather Forecasting System — full pipeline",
) -> None:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        log.error(
            "GITHUB_TOKEN environment variable not set.\n"
            "  Linux/macOS: export GITHUB_TOKEN=ghp_your_token\n"
            "  Windows    : set GITHUB_TOKEN=ghp_your_token"
        )
        sys.exit(1)

    log.info("=" * 60)
    log.info("Weather Forecasting — GitHub Publisher")
    log.info(f"  Repo    : {repo_name}")
    log.info(f"  Private : {private}")
    log.info("=" * 60)

    # Step 1: Init repo
    init_git_repo()
    configure_git_user()

    # Step 2: Stage and commit
    stage_and_commit(commit_message)

    # Step 3: Create GitHub repo and get URL
    clone_url = create_github_repo(token, repo_name, description, private)

    # Step 4: Set remote and push
    set_remote(clone_url)
    success = push(branch=branch, force=force)

    if success:
        # Step 5: Update topics
        update_github_description(token, repo_name, description)

        print("\n" + "═" * 60)
        print("  ✓ Successfully published to GitHub!")
        print("─" * 60)
        clean_url = clone_url.replace(f"https://{token}@", "https://")
        html_url = clean_url.replace(".git", "")
        print(f"  URL: {html_url}")
        print("═" * 60 + "\n")
    else:
        log.error("Push failed. Check your credentials and try again.")


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Publish project to GitHub.")
    p.add_argument("--repo-name", default="weather-forecasting",
                   help="GitHub repository name (default: weather-forecasting)")
    p.add_argument("--description", default="Research-grade weather forecasting with 21 ML/DL models",
                   help="Repository description")
    p.add_argument("--private", action="store_true", help="Create as private repo")
    p.add_argument("--branch", default="main", help="Git branch (default: main)")
    p.add_argument("--force", action="store_true", help="Force push")
    p.add_argument("--message", default="Weather Forecasting System — full pipeline",
                   help="Commit message")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    publish(
        repo_name=args.repo_name,
        description=args.description,
        private=args.private,
        branch=args.branch,
        force=args.force,
        commit_message=args.message,
    )
