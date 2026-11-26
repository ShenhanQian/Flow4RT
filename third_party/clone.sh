#!/usr/bin/env bash
# Clones the official repositories listed in repos.txt into third_party/<name> at the pinned
# commits, and applies third_party/patches/<name>.patch if present.
#   bash third_party/clone.sh            # all
#   bash third_party/clone.sh St4RTrack  # a subset
set -euo pipefail
cd "$(dirname "$0")"
grep -v '^\s*#' repos.txt | while read -r name url commit; do
    [ -z "${name:-}" ] && continue
    if [ $# -gt 0 ] && [[ ! " $* " == *" $name "* ]]; then continue; fi
    if [ ! -d "$name/.git" ]; then
        git clone --quiet "$url" "$name"
    fi
    git -C "$name" fetch --quiet origin "$commit" 2>/dev/null || true
    git -C "$name" checkout --quiet "$commit"
    if [ -f "patches/$name.patch" ]; then
        git -C "$name" apply --check "../patches/$name.patch" 2>/dev/null \
            && git -C "$name" apply "../patches/$name.patch"
    fi
    echo "$name @ $(git -C "$name" rev-parse --short HEAD)"
done
