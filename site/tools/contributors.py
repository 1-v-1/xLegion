#!/usr/bin/env python3
"""Fill the home page's contributors strip, in place, at publish time.

    python3 contributors.py <published index.html>

Replaces the line `<!-- contributors -->` with one <li> per contributor of eelgaev/Legion (avatar and login,
linking to the GitHub profile; bots skipped), from `gh api` when gh is installed, else the public GitHub REST API
(no token needed). If both fail the marker is just removed, so the strip keeps only its Contribute link. Never
fails the publish: it always exits 0. Python standard library only.
"""

import html
import json
import shutil
import subprocess
import sys
import urllib.request

REPO = "eelgaev/Legion"
MARKER = "<!-- contributors -->"


def fetch():
    if shutil.which("gh"):
        try:
            out = subprocess.run(["gh", "api", f"repos/{REPO}/contributors?per_page=100"],
                                 capture_output=True, text=True, timeout=30, check=True).stdout
            return json.loads(out)
        except (subprocess.SubprocessError, OSError, ValueError):
            pass
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/contributors?per_page=100",
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "legion-site"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def items(people):
    out = []
    for p in people:
        login = p.get("login") or ""
        if not login or p.get("type") == "Bot" or login.endswith("[bot]"):
            continue
        avatar = p.get("avatar_url") or f"https://avatars.githubusercontent.com/{login}"
        avatar += ("&" if "?" in avatar else "?") + "s=64"
        name = html.escape(login)
        out.append(f'        <li><a href="https://github.com/{name}"><img src="{html.escape(avatar)}" alt="" '
                   f'width="32" height="32" loading="lazy">{name}</a></li>')
    return out


def main():
    path = sys.argv[1]
    page = open(path, encoding="utf-8").read()
    try:
        rows = items(fetch())
    except Exception as e:  # noqa: BLE001 - the strip is optional, the publish must go on
        print(f"contributors: GitHub API failed ({e}); strip keeps only the Contribute link", file=sys.stderr)
        rows = []
    lines = [l for l in page.split("\n")]
    out = []
    for l in lines:
        if l.strip() == MARKER:
            out.extend(rows)
        else:
            out.append(l)
    open(path, "w", encoding="utf-8").write("\n".join(out))
    print(f"contributors: {len(rows)} listed")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print(f"contributors: skipped ({e})", file=sys.stderr)
    sys.exit(0)
