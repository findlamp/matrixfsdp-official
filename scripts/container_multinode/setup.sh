#!/usr/bin/env bash
# Provision Apple `container` machines for multi-node CPU/gloo testing.
#
# Creates N Linux micro-VMs that all share ONE Python environment and ONE
# repo checkout through the auto-mounted host home directory (nothing is
# copied into the machines). Verified on container 1.0.0 / macOS 26.2; see
# docs/container_multi_node_testing.md for background and known issues.
#
# Usage: scripts/container_multinode/setup.sh
set -euo pipefail

NODES=(node-a0 node-a1 node-b0 node-b1)
CPUS=2
MEMORY=4G
IMAGE=mfsdp-node:latest
WORKDIR="$HOME/.matrix-fsdp-multinode"
VENV="$HOME/.mfsdp-vmenv"
WHEELS="$WORKDIR/wheels"
PYPI_MIRROR="${PYPI_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"

mkdir -p "$WORKDIR/logs" "$WHEELS"

echo "== [1/5] guest image (python + dummy /sbin/init; machines require an init) =="
if ! container image list | grep -q "^mfsdp-node"; then
  BUILD_DIR=$(mktemp -d)
  cat > "$BUILD_DIR/Dockerfile" <<'EOF'
FROM python:3.12-slim
RUN printf '#!/bin/sh\nexec sleep infinity\n' > /sbin/init && chmod +x /sbin/init
EOF
  # buildkit runs under Rosetta; install once with: softwareupdate --install-rosetta
  (cd "$BUILD_DIR" && container build -t "$IMAGE" .)
  rm -rf "$BUILD_DIR"
else
  echo "image $IMAGE already present"
fi

echo "== [2/5] machines (never use --no-boot: 1.0 machines created that way fail to boot) =="
created=0
for node in "${NODES[@]}"; do
  if container machine list | grep -q "^$node "; then
    echo "machine $node already exists"
    continue
  fi
  container machine create "$IMAGE" --name "$node" --cpus "$CPUS" --memory "$MEMORY"
  created=1
done
if [[ "$created" == "1" ]]; then
  # Freshly created machines fail to boot until the system services restart.
  container system stop || true
  container system start
fi

echo "== [3/5] linux aarch64 wheels (guests have no internet; sideload via shared home) =="
if ! ls "$WHEELS"/torch-*+cpu*aarch64*.whl >/dev/null 2>&1; then
  pip download -q --no-deps -d "$WHEELS" \
    --platform manylinux_2_28_aarch64 --python-version 3.12 --only-binary=:all: \
    --index-url https://download.pytorch.org/whl/cpu torch
  pip download -q --no-deps -d "$WHEELS" \
    --platform manylinux_2_28_aarch64 --python-version 3.12 --only-binary=:all: \
    -i "$PYPI_MIRROR" numpy markupsafe
  pip download -q --no-deps -d "$WHEELS" \
    --python-version 3.12 --only-binary=:all: -i "$PYPI_MIRROR" \
    filelock typing-extensions sympy networkx jinja2 fsspec "mpmath<1.4" "setuptools<82"
else
  echo "wheels already downloaded"
fi

echo "== [4/5] shared venv (one env on the home mount, every machine references it) =="
cat > "$WORKDIR/provision.sh" <<EOF
#!/bin/sh
# NOTE: multi-word 'machine run -- sh -c ...' commands get re-tokenized by the
# CLI and silently run the wrong thing; always execute script files like this one.
set -e
if [ ! -x "$VENV/bin/python3" ]; then
  python3 -m venv --copies "$VENV"
fi
"$VENV/bin/pip" install -q --no-index --find-links "$WHEELS" torch numpy
"$VENV/bin/python3" -c "import torch; print('torch', torch.__version__, 'gloo:', torch.distributed.is_gloo_available())"
EOF
chmod +x "$WORKDIR/provision.sh"
container machine run -n "${NODES[0]}" -- bash "$WORKDIR/provision.sh"

echo "== [5/5] verify every node sees the shared env and repo =="
REPO_DIR=$(cd "$(dirname "$0")/../.." && pwd)
cat > "$WORKDIR/verify.py" <<EOF
import pathlib, socket, torch
print(socket.gethostname(), "ok torch", torch.__version__, "repo:", pathlib.Path("$REPO_DIR/setup.py").exists())
EOF
for node in "${NODES[@]}"; do
  container machine run -n "$node" -- "$VENV/bin/python3" "$WORKDIR/verify.py" 2>&1 | tail -1
done

echo "done. run a workload with: scripts/container_multinode/run_multinode.sh <payload.py> [args...]"
