#!/usr/bin/env bash
# Harness-K installer — configures the harness for use from any directory.
#
#   git clone https://github.com/Kunal19xx/Harness-K.git
#   cd Harness-K && scripts/install.sh
#
# Installs:
#   ~/.config/harness-k/settings.toml   user-level configuration
#   ~/.local/bin/harness-k              launcher (workspace = current dir)
#   ~/.local/share/harness-k/           data dir (sessions, skills)
#
# Deliberately does NOT: create a venv, run sudo/pacman, or modify the
# system Python.  It reuses $HOME/.venv when it is usable, else the system
# python3, and tells you what is missing otherwise.
#
# Environment knobs at install time:
#   HARNESS_K_BASE_URL   model endpoint (default http://127.0.0.1:8080)
#   HARNESS_K_MODEL      model id served by the endpoint
set -Eeuo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
HOME_DIR="${HOME:-}"

VENV="$HOME_DIR/.venv"
DATA="$HOME_DIR/.local/share/harness-k"
CONFIG_DIR="$HOME_DIR/.config/harness-k"
CONFIG="$CONFIG_DIR/settings.toml"
BIN="$HOME_DIR/.local/bin"
LAUNCHER="$BIN/harness-k"

# The harness client appends /v1/chat/completions to base_url, so the
# endpoint itself must NOT carry a /v1 suffix.
MODEL_URL="${HARNESS_K_BASE_URL:-http://127.0.0.1:8080}"
MODEL="${HARNESS_K_MODEL:-Qwen4-35B-A3B}"

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

check_command() {
    command -v "$1" >/dev/null 2>&1 ||
        die "Missing dependency: $1"
}

[[ -n "$HOME_DIR" ]] || die "HOME is not set."
[[ -f "$REPO_DIR/main.py" ]] ||
    die "Run this installer from the Harness-K repository."

# bubblewrap is required: run_command fails closed without it (there is no
# host-execution fallback).  Install it with your package manager, e.g.
#   sudo pacman -S bubblewrap        (Arch/CachyOS)
#   sudo apt install bubblewrap      (Debian/Ubuntu)
#   sudo dnf install bubblewrap      (Fedora)
check_command python3
check_command bwrap

# ---------------------------------------------------------------------------
# Interpreter: prefer $HOME/.venv (system-site-packages recommended), else
# system python3.  Never create a new environment.
# ---------------------------------------------------------------------------
have_runtime() {
    local py=$1
    [[ -x "$py" ]] || return 1
    "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 14) else 1)' 2>/dev/null || return 1
    local module
    for module in textual rich httpx; do
        "$py" -c "import $module" 2>/dev/null || return 1
    done
    return 0
}

PYTHON=""
for candidate in "$VENV/bin/python" "$(command -v python3)"; do
    [[ -n "$candidate" ]] || continue
    if have_runtime "$candidate"; then
        PYTHON="$candidate"
        break
    fi
done

if [[ -z "$PYTHON" ]]; then
    printf 'Error: no usable Python 3.14+ interpreter with textual, rich and httpx.\n' >&2
    printf 'Tried: %s, %s\n' "$VENV/bin/python" "$(command -v python3)" >&2
    printf 'Create/reuse a venv with system-site-packages, e.g.:\n' >&2
    printf '  python3 -m venv --system-site-packages %s\n' "$VENV" >&2
    printf 'or install the dependencies through your package manager.\n' >&2
    printf 'Nothing was installed automatically.\n' >&2
    exit 1
fi
printf 'Using Python: %s (%s)\n' "$PYTHON" "$("$PYTHON" --version 2>&1)"

# ---------------------------------------------------------------------------
# Directories.
# ---------------------------------------------------------------------------
mkdir -p "$DATA/skills" "$CONFIG_DIR" "$BIN"
chmod 700 "$DATA" "$CONFIG_DIR"

if [[ -e "$CONFIG" ]]; then
    printf 'Note: overwriting existing configuration: %s\n' "$CONFIG"
fi

# ---------------------------------------------------------------------------
# Sandbox visibility: which host trees must be reachable from sandboxed
# shell commands.  [workspace].read_roots binds them read-only into the
# bubblewrap sandbox at the same absolute path; [sandbox].path_roots and
# [sandbox].ld_roots additionally prepend to PATH / LD_LIBRARY_PATH inside
# the sandbox (the host's own values are cleared by --clearenv).
# ---------------------------------------------------------------------------
toml_str() {
    # Escape a value for a TOML basic string (backslash, double quote).
    local s=${1//\\/\\\\}
    s=${s//\"/\\\"}
    printf '"%s"' "$s"
}

READ_ROOTS=()
[[ -d "$VENV" ]] && READ_ROOTS+=("$VENV")
[[ -d /opt/intel/oneapi ]] && READ_ROOTS+=("/opt/intel/oneapi")

render_array() {
    local out="[" first=1 item
    for item in "$@"; do
        ((first)) || out+=", "
        first=0
        out+="$(toml_str "$item")"
    done
    out+="]"
    printf '%s' "$out"
}

READ_ROOTS_TOML="$(render_array ${READ_ROOTS[@]+"${READ_ROOTS[@]}"})"

PATH_ROOTS_TOML="[]"
if [[ -d "$VENV/bin" ]]; then
    PATH_ROOTS_TOML="$(render_array "$VENV/bin")"
fi

# Library directories: start from whatever the invoking shell exports
# (CUDA toolkit, oneAPI — the host's torch depends on these), then add the
# standard install locations for shells that did not export them.
LD_ROOTS=()
add_ld_root() {
    local d existing known
    for d in "$@"; do
        [[ -d "$d" ]] || continue
        known=0
        for existing in ${LD_ROOTS[@]+"${LD_ROOTS[@]}"}; do
            [[ "$existing" == "$d" ]] && { known=1; break; }
        done
        ((known)) || LD_ROOTS+=("$d")
    done
}
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    IFS=':' read -ra _ld_parts <<< "$LD_LIBRARY_PATH"
    add_ld_root "${_ld_parts[@]}"
fi
add_ld_root \
    /opt/cuda/lib64 /opt/cuda/targets/x86_64-linux/lib /opt/cuda/extras/CUPTI/lib64 \
    /usr/local/cuda/lib64 /usr/local/cuda/targets/x86_64-linux/lib \
    /usr/local/cuda/extras/CUPTI/lib64 \
    /opt/intel/oneapi/mkl/latest/lib /opt/intel/oneapi/mkl/latest/lib/intel64 \
    /opt/intel/oneapi/compiler/latest/lib /opt/intel/oneapi/tbb/latest/lib
LD_ROOTS_TOML="$(render_array ${LD_ROOTS[@]+"${LD_ROOTS[@]}"})"

# ---------------------------------------------------------------------------
# Sandbox default profile: torch/CUDA reserve large virtual address ranges
# at import time, which the 4 GiB RLIMIT_AS of the workspace / workspace-
# network profiles kills before any real work happens.  When GPU devices
# are present, default to workspace-gpu (no address-space cap, thread
# caps, sandbox-local caches, NVIDIA device nodes + ro /sys bound).
# Otherwise keep workspace-network (the historical default).
# ---------------------------------------------------------------------------
PROFILE="workspace-network"
if compgen -G "/dev/nvidia*" >/dev/null 2>&1 || [[ -e /dev/dri ]] ||
    { command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; }; then
    PROFILE="workspace-gpu"
fi

# ---------------------------------------------------------------------------
# Generate user configuration.
# ---------------------------------------------------------------------------
cat > "$CONFIG" <<EOF
# Harness-K user configuration (generated by scripts/install.sh).

[model]
base_url = $(toml_str "$MODEL_URL")
model = $(toml_str "$MODEL")
temperature = 0.8
request_timeout = 900

[app]
data_dir = $(toml_str "$DATA")
default_mode = "chat"

[workspace]
# Extra directories visible to the read tools AND bound read-only into the
# bubblewrap sandbox at the same absolute path (user venv, oneAPI).
read_roots = $READ_ROOTS_TOML

[sandbox]
enabled = true
# Detected at install time: GPU devices present -> workspace-gpu (no
# RLIMIT_AS cap, 8-thread BLAS/OMP caps, /tmp caches, device nodes bound);
# otherwise workspace-network.  The agent can still request any allowed
# profile per run_command call.
default_profile = "$PROFILE"
network = true
# Allow the workspace-python / workspace-gpu profiles (torch/CUDA: no
# RLIMIT_AS, sandbox-local caches; workspace-gpu also binds the NVIDIA
# device nodes and a read-only /sys that exist on the host).
python_profile = true
# Bound read-only into the sandbox AND prepended to its PATH, so sandboxed
# commands can run the user venv's interpreter by bare name.
path_roots = $PATH_ROOTS_TOML
# Bound read-only into the sandbox AND prepended to LD_LIBRARY_PATH (CUDA
# toolkit / oneAPI library directories the host exports).
ld_roots = $LD_ROOTS_TOML

[permissions]
approval_mode = "ask"
allow_workspace_reads = true
ask_before_workspace_writes = true
ask_before_commands = true
deny_privilege_escalation = true

[skills]
enabled = true
roots = $(render_array "$DATA/skills" "$REPO_DIR/skills")
auto_select = false
EOF

# ---------------------------------------------------------------------------
# Generate launcher.  The workspace is the directory harness-k was started
# from; it refuses $HOME and /.
# ---------------------------------------------------------------------------
LAUNCHER_TEMPLATE=$(cat <<'LAUNCHER_EOF'
#!/usr/bin/env bash
# harness-k — open the Harness-K TUI with the current directory as workspace.
set -Eeuo pipefail

REPO_DIR="@REPO_DIR@"
HOME_DIR="$HOME"
VENV="$HOME_DIR/.venv"
CONFIG="$HOME_DIR/.config/harness-k/settings.toml"

WORKSPACE="$(pwd -P)"

case "$WORKSPACE" in
    "$HOME_DIR"|/)
        echo "harness-k: enter a project directory first (not \$HOME or /)." >&2
        exit 1
        ;;
esac

[[ -f "$REPO_DIR/main.py" ]] || {
    echo "harness-k: repository not found: $REPO_DIR" >&2
    exit 1
}

if [[ -x "$VENV/bin/python" ]]; then
    PYTHON="$VENV/bin/python"
else
    PYTHON="$(command -v python3)" || {
        echo "harness-k: no python3 on PATH." >&2
        exit 1
    }
fi

export LOCAL_AGENT_WORKSPACE="$WORKSPACE"
# The config file's [model].base_url wins unless overridden here at runtime.
if [[ -n "${HARNESS_K_BASE_URL:-}" ]]; then
    export LOCAL_AGENT_BASE_URL="$HARNESS_K_BASE_URL"
fi

exec "$PYTHON" "$REPO_DIR/main.py" "$CONFIG" "$@"
LAUNCHER_EOF
)

# Parameter-expansion substitution (sed-unsafe characters in paths are fine).
printf '%s\n' "${LAUNCHER_TEMPLATE//@REPO_DIR@/$REPO_DIR}" > "$LAUNCHER"
chmod 755 "$LAUNCHER"

# ---------------------------------------------------------------------------
# Ensure the launcher is discoverable.  CachyOS/fish first, then bash.
# ---------------------------------------------------------------------------
case ":$PATH:" in
    *":$BIN:"*) ;;
    *)
        if command -v fish >/dev/null 2>&1; then
            # fish_add_path persists to fish's universal variables.
            fish -c "fish_add_path '$BIN'" >/dev/null 2>&1 || true
        fi
        if [[ -f "$HOME_DIR/.bashrc" ]] && ! grep -qsF '.local/bin' "$HOME_DIR/.bashrc"; then
            printf '\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$HOME_DIR/.bashrc"
        fi
        printf 'Note: open a new shell (or re-login) so ~/.local/bin is on PATH.\n'
        ;;
esac

# ---------------------------------------------------------------------------
# Verify the install end-to-end.
# ---------------------------------------------------------------------------
"$PYTHON" "$REPO_DIR/main.py" --version >/dev/null 2>&1 ||
    die "Verification failed: '$PYTHON $REPO_DIR/main.py --version' errored."

echo
echo "Harness-K installed."
echo "Launcher: $LAUNCHER"
echo "Config:   $CONFIG"
echo "Data:     $DATA"
echo "Sandbox read roots: $READ_ROOTS_TOML"
echo "Sandbox path roots: $PATH_ROOTS_TOML"
echo "Sandbox ld roots:   $LD_ROOTS_TOML"
echo "Sandbox profile:    $PROFILE"
echo
echo "Run:"
echo "  cd /path/to/project"
echo "  harness-k"
echo
echo "Check the model endpoint:"
echo "  curl $MODEL_URL/v1/models"