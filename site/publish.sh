#!/bin/bash
# Publish site/ to the gh-pages branch, which GitHub Pages serves (Settings > Pages > Deploy from a
# branch > gh-pages, / (root)). The site is copied as is, plus the two images it shares with the repo
# (docs/legion.png and web/legion.svg), the Models page's tables filled in from README.md and a .nojekyll
# file; site/tools, this script and the README stay out.
#
#   site/publish.sh                 commit the site on top of gh-pages (or as its first commit) and push it
#   site/publish.sh --no-push       make the commit only, and print it
#   site/publish.sh --out DIR       only write the site to DIR, to preview it (python3 -m http.server -d DIR)
#   options: --remote NAME (default origin), --branch NAME (default gh-pages)
#
# Each publish is one new commit on gh-pages whose tree is exactly the site, so it never needs a force push.
set -euo pipefail

remote=origin branch=gh-pages out="" push=1
while [ $# -gt 0 ]; do
    case "$1" in
        --out) out=$2; shift 2 ;;
        --remote) remote=$2; shift 2 ;;
        --branch) branch=$2; shift 2 ;;
        --no-push) push=0; shift ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "publish.sh: unknown option $1" >&2; exit 2 ;;
    esac
done

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
site=$repo/site

stage() { # stage <dir>: the published tree
    local dir=$1
    mkdir -p "$dir"
    (cd "$site" && find . -path ./tools -prune -o -type f ! -name publish.sh ! -name README.md -print) |
        while read -r f; do mkdir -p "$dir/$(dirname "$f")"; cp "$site/$f" "$dir/$f"; done
    # The Models page's benchmark tables come from the README's at publish time.
    python3 "$site/tools/readme_tables.py" "$repo/README.md" "$site/models.html" > "$dir/models.html"
    # The home page's contributors strip, from the GitHub API (keeps only its Contribute link if that fails).
    python3 "$site/tools/contributors.py" "$dir/index.html" || true
    cp "$repo/docs/legion.png" "$dir/assets/legion.png"
    cp "$repo/web/legion.svg" "$dir/assets/legion.svg"
    touch "$dir/.nojekyll"
}

if [ -n "$out" ]; then
    # A preview goes to a new or empty directory, or one an earlier preview wrote (it is emptied, so pages
    # removed from site/ go too), and never inside site/, which stage() copies from.
    mkdir -p "$out"
    out=$(cd "$out" && pwd -P)
    case "$out/" in "$(cd "$site" && pwd -P)/"*)
        echo "publish.sh: --out must be outside $site" >&2; exit 2 ;;
    esac
    if [ -n "$(ls -A "$out")" ]; then
        if [ ! -e "$out/.legion-site-preview" ]; then
            echo "publish.sh: $out is not empty and not an earlier preview; give a new directory" >&2; exit 2
        fi
        find "$out" -mindepth 1 -delete
    fi
    stage "$out"
    touch "$out/.legion-site-preview"
    echo "site written to $out"
    exit 0
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
stage "$tmp/site"

cd "$repo"
gitdir=$(git rev-parse --absolute-git-dir)
src=$(git rev-parse --short HEAD)
parent=""
# ls-remote --exit-code: 0 = the branch exists, 2 = it does not (first publish); anything else is a failed
# lookup, and committing then would start a new history instead of building on the published one.
status=0
git ls-remote --exit-code --heads "$remote" "$branch" >/dev/null || status=$?
case $status in
    0) git fetch -q "$remote" "$branch"; parent=$(git rev-parse FETCH_HEAD) ;;
    2) ;;
    *) echo "publish.sh: could not read $branch from $remote (ls-remote exit $status)" >&2; exit 1 ;;
esac

tree=$(cd "$tmp/site" && export GIT_INDEX_FILE=$tmp/index &&
    git --git-dir="$gitdir" --work-tree=. add -A -f . && git --git-dir="$gitdir" write-tree)

if [ -n "$parent" ] && [ "$(git rev-parse "$parent^{tree}")" = "$tree" ]; then
    echo "gh-pages already has this site ($src); nothing to publish"
    exit 0
fi

commit=$(git commit-tree "$tree" ${parent:+-p "$parent"} -m "Publish the website from $src")
echo "site commit $commit (from $src)"
if [ "$push" = 1 ]; then
    git push "$remote" "$commit:refs/heads/$branch"
fi
