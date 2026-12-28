#!/bin/bash
# run.sh [setup|build|check|measure|all]: compares three changes of tract, each alone, with their common base.
# Needs Ubuntu, sudo for the packages, and a machine that does nothing else. Everything stays in this directory.
set -euo pipefail; cd "$(dirname "$0")"; export PATH="$HOME/.cargo/bin:$PATH"
REPO=${REPO:-https://github.com/lapoule-dev/tract}
BASE=46b717e
# version:commit, each put alone on the base.
VERSIONS="base:$BASE store-axis:a042fa9 merge:3122305 batched:b88add8 control:$BASE"
setup() {
  sudo apt-get update -q; sudo apt-get install -yq build-essential git python3-venv curl util-linux
  command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  [ -d tract ] || git clone -q "$REPO" tract
  git -C tract fetch -q origin '+refs/heads/up/*:refs/remotes/origin/up/*'
  [ -d venv ] || python3 -m venv venv
  venv/bin/pip -q install numpy onnx==1.24.0 onnxruntime==1.32.0
  venv/bin/python models.py
}
build() {
  mkdir -p bin
  for v in $VERSIONS; do n=${v%%:*} h=${v##*:}
    # `control` is a second copy of the base: the control.
    if [ "$n" = control ]; then cp bin/base bin/control; continue; fi
    [ -f "bin/$n" ] && continue
    git -C tract checkout -q -f --detach "$BASE"
    [ "$n" = base ] || git -C tract cherry-pick --no-commit "$h"
    (cd runner && cargo build --release -q); cp runner/target/release/runner "bin/$n"; echo "built $n $h"
  done
}
case ${1:-all} in
  setup) setup;; build) build;; check) venv/bin/python measure.py check;; measure) venv/bin/python measure.py "${@:2}";;
  all) setup; build; venv/bin/python measure.py check; venv/bin/python measure.py; tar czf results.tar.gz results; echo "done: results.tar.gz";;
esac
