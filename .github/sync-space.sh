#!/usr/bin/env bash
# Rebuild the Hugging Face Space contents from this repository.
#
#   .github/sync-space.sh <space-clone-dir>
#
# The Space is a pure function of this repo: the demo files listed in SYNC, plus
#   README.md       <- .github/space/README.md (Space metadata header + description)
#   .gitattributes  <- .github/space/.gitattributes (Git LFS patterns)
#   requirements.txt   generated from the dependencies in pyproject.toml
# Run from the repository root. Commits in the Space clone, but does not push.
set -euo pipefail

SPACE_DIR=${1:?usage: sync-space.sh <space-clone-dir>}
SYNC=(LICENSE NOTICE app.py visualize.py flow4rt viewer examples)
EXTRA_REQUIREMENTS=(spaces)  # ZeroGPU; gradio itself comes from sdk_version in the README header

SRC=$(pwd)
SHA=$(git rev-parse --short HEAD)

# Clear the Space clone, so files deleted or renamed here also disappear from the Space
# (git add -A records the deletions).
find "$SPACE_DIR" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +

for path in "${SYNC[@]}"; do
  cp -r "$SRC/$path" "$SPACE_DIR/"
done
find "$SPACE_DIR" -name __pycache__ -type d -prune -exec rm -rf {} +
cp "$SRC/.github/space/README.md" "$SRC/.github/space/.gitattributes" "$SPACE_DIR/"

python3 - "$SRC/pyproject.toml" "${EXTRA_REQUIREMENTS[@]}" > "$SPACE_DIR/requirements.txt" <<'EOF'
import sys
try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib
with open(sys.argv[1], "rb") as f:
    deps = tomllib.load(f)["project"]["dependencies"]
# Servers have no display, so use the headless OpenCV build.
deps = [d.replace("opencv-python", "opencv-python-headless", 1) if d.startswith("opencv-python") else d
        for d in deps]
print("\n".join(deps + sys.argv[2:]))
EOF

cd "$SPACE_DIR"
git add -A
if git diff --cached --quiet; then
  echo "Space is already up to date with $SHA"
  exit 0
fi
git commit -q -m "Sync from GitHub main@$SHA"
git show --stat --format='%h %s' HEAD
