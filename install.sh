#!/usr/bin/env bash
# Installs the vpipe command-line tools (vpipe-source, vpipe-sink, ...) from this
# checkout into <prefix>/bin, and optionally the Python plugins (vpipe-detect, ...)
# and a development environment.
#
# Missing requirements are installed after asking: system packages with apt
# (Linux) or Homebrew (macOS), Rust with rustup, uv with its official installer.
# Run ./install.sh --help for the options.
#
# It must run on macOS's bash 3.2: an empty array is expanded as
# ${a[@]+"${a[@]}"}, since "${a[@]}" fails there under set -u.
#
# The check_/how_/install_ functions are called by name (check_"$id"), which
# the linter can't follow
# shellcheck disable=SC2329
set -euo pipefail

RUST_MIN="1.95" # rust-version in Cargo.toml
FFMPEG_MIN="6.1" # -stats_mux_pre, which gives vpipe-source the time of each frame
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Where cargo puts its builds: target/ unless CARGO_TARGET_DIR says otherwise
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO/target}"

PREFIX="${HOME}/.local"
DEV=0
PLUGINS=0
YES=0
NO_DEPS=0
CHECK=0
UNINSTALL=0

usage() {
    cat <<EOF
Usage: ./install.sh [options]

Builds the vpipe command-line tools and installs them into <prefix>/bin.

Options:
  --prefix DIR   install into DIR/bin (default: ~/.local)
  --plugins      also install the Python plugins (vpipe-detect, ...) with uv
  --dev          also set up a development environment (uv sync --dev, invoke build)
  -y, --yes      install missing requirements without asking
  --no-deps      never install requirements: stop if one is missing
  --check        only report which requirements are installed, change nothing
  --uninstall    remove the tools installed in <prefix>/bin, and the plugins
  -h, --help     show this help

Requirements: a C compiler, Rust $RUST_MIN+ and ffmpeg $FFMPEG_MIN+ (with ffprobe).
With --plugins or --dev, also uv, and optionally clang for Tinygrad's CPU device.
EOF
}

die() {
    printf 'install.sh: %s\n' "$*" >&2
    exit 1
}

while (($#)); do
    case "$1" in
    --prefix)
        (($# >= 2)) || die "--prefix needs a directory"
        PREFIX="$2"
        shift
        ;;
    --prefix=*) PREFIX="${1#--prefix=}" ;;
    --plugins) PLUGINS=1 ;;
    --dev) DEV=1 ;;
    -y | --yes) YES=1 ;;
    --no-deps) NO_DEPS=1 ;;
    --check) CHECK=1 ;;
    --uninstall) UNINSTALL=1 ;;
    -h | --help)
        usage
        exit 0
        ;;
    *) die "unknown option: $1 (see --help)" ;;
    esac
    shift
done
BIN_DIR="${PREFIX%/}/bin"

# --- Helpers ----------------------------------------------------------------

has() { command -v "$1" >/dev/null 2>&1; }

# uv's installer puts it in ~/.local/bin, which a new shell may not have on its PATH:
# without it, --uninstall wouldn't find the plugins, and a second run would install
# uv again
if ! has uv && [[ -x "$HOME/.local/bin/uv" ]]; then
    export PATH="$HOME/.local/bin:$PATH"
fi

# Prints a command, then runs it
run() {
    printf '+ %s\n' "$*"
    "$@"
}

# Asks a yes/no question on the terminal. No terminal means no.
confirm() {
    ((YES)) && return 0
    local answer
    read -r -p "$1 [y/N] " answer 2>/dev/null </dev/tty || return 1
    [[ "$answer" == [yY]* ]]
}

# version_ge A B: whether version A >= version B (MAJOR.MINOR.PATCH, pure bash:
# macOS has neither GNU sort -V nor a recent bash)
version_ge() {
    local -a have need
    local i x y
    IFS=. read -r -a have <<<"$1"
    IFS=. read -r -a need <<<"$2"
    for i in 0 1 2; do
        x="${have[i]:-0}"
        y="${need[i]:-0}"
        x="${x%%[!0-9]*}"
        y="${y%%[!0-9]*}"
        ((10#${x:-0} > 10#${y:-0})) && return 0
        ((10#${x:-0} < 10#${y:-0})) && return 1
    done
    return 0
}

# Runs a command as root: directly when already root, through sudo otherwise
as_root() {
    if [[ "$(id -u)" == 0 ]]; then
        run "$@"
    else
        run sudo "$@"
    fi
}

# The binaries of crates/vpipe-cli: one folder each, src/bin/<name>/main.rs
cli_binaries() {
    local entry
    for entry in "$REPO"/crates/vpipe-cli/src/bin/*; do
        basename "$entry" .rs
    done
}

# Tools of earlier versions, which install and --uninstall remove from BIN_DIR:
# vpipe-stats is vpipe-probe now
retired_binaries() {
    echo vpipe-stats
}

# Removes a tool from BIN_DIR, with sudo when BIN_DIR isn't writable
remove_tool() {
    if [[ -w "$BIN_DIR" ]]; then
        run rm -f "$BIN_DIR/$1"
    else
        as_root rm -f "$BIN_DIR/$1"
    fi
}

# The official plugins: plugins/<name>/, one Python project each, named after its command
plugin_names() {
    local dir
    for dir in "$REPO"/plugins/*/; do
        [[ -f "$dir/pyproject.toml" ]] && basename "$dir"
    done
}

# The plugins' environments that uv knows of. "vpipe" held all of them, before
# they were projects of their own.
installed_plugins() {
    has uv || return 0
    local names
    names=" $(plugin_names | tr '\n' ' ')vpipe "
    uv tool list 2>/dev/null | awk -v names="$names" 'index(names, " " $1 " ") { print $1 }'
}

# --- Platform ---------------------------------------------------------------

case "$(uname -s)" in
Linux) OS=linux ;;
Darwin) OS=macos ;;
*) die "unsupported system: $(uname -s) (vpipe supports Linux and macOS)" ;;
esac

if [[ "$OS" == macos ]] && has brew; then
    PM=brew
elif [[ "$OS" == linux ]] && has apt-get; then
    PM=apt
else
    PM=none
fi

APT_UPDATED=0
# install_package APT_NAME BREW_NAME
install_package() {
    case "$PM" in
    apt)
        if ((!APT_UPDATED)); then
            as_root apt-get update
            APT_UPDATED=1
        fi
        as_root apt-get install -y "$1"
        ;;
    brew) run brew install "$2" ;;
    *) return 1 ;;
    esac
}

# package_command APT_NAME BREW_NAME: the command install_package would run
package_command() {
    case "$PM" in
    apt) echo "sudo apt-get install $1" ;;
    brew) echo "brew install $2" ;;
    *) echo "your package manager (package: $1)" ;;
    esac
}

# --- Requirements -----------------------------------------------------------
#
# Each requirement has:
#   check_<id>    prints what is installed; fails when missing or too old
#   how_<id>      prints how to install it
#   install_<id>  installs it

check_cc() {
    if [[ "$OS" == macos ]]; then
        xcode-select -p >/dev/null 2>&1 || return 1
        echo "Xcode command line tools"
    else
        has cc || return 1
        cc --version 2>/dev/null | head -n 1
    fi
}
how_cc() {
    if [[ "$OS" == macos ]]; then
        echo "xcode-select --install"
    else
        package_command build-essential build-essential
    fi
}
install_cc() {
    if [[ "$OS" == macos ]]; then
        # Opens a system dialog: the install finishes outside this script
        run xcode-select --install || true
        die "finish installing the Xcode command line tools, then run ./install.sh again"
    fi
    install_package build-essential build-essential
}

check_rust() {
    has rustc && has cargo || return 1
    local version
    version="$(rustc --version | awk '{print $2}')"
    if ! version_ge "$version" "$RUST_MIN"; then
        echo "$version, too old (needs $RUST_MIN+)"
        return 1
    fi
    echo "$version"
}
how_rust() {
    if has rustup; then
        echo "rustup update stable"
    else
        echo "rustup, from https://rustup.rs"
    fi
}
install_rust() {
    if has rustup; then
        run rustup update stable
    elif has rustc; then
        # A distribution's rustc can't be updated by rustup: don't install a second one
        die "rustc $(rustc --version | awk '{print $2}') doesn't come from rustup: remove it, then install Rust $RUST_MIN+ from https://rustup.rs"
    else
        has curl || die "curl is needed to download rustup"
        printf '+ curl https://sh.rustup.rs | sh -s -- -y --profile minimal\n'
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
        # shellcheck source=/dev/null
        source "$HOME/.cargo/env"
    fi
}

check_ffmpeg() {
    has ffmpeg && has ffprobe || return 1
    local version
    version="$(ffmpeg -version | head -n 1 | awk '{print $3}')"
    # Releases print 6.1.1 or n7.1. Builds from git print N-<commits>-g<hash>: they
    # are newer than the releases, so they pass
    if [[ "${version#n}" =~ ^[0-9] ]] && ! version_ge "${version#n}" "$FFMPEG_MIN"; then
        echo "$version, too old (needs $FFMPEG_MIN+)"
        return 1
    fi
    echo "$version"
}
how_ffmpeg() { package_command ffmpeg ffmpeg; }
install_ffmpeg() { install_package ffmpeg ffmpeg; }

# Shipped in the ffmpeg packages of apt and Homebrew
check_ffplay() {
    has ffplay || return 1
    ffplay -version | head -n 1 | awk '{print $3}'
}
how_ffplay() { package_command ffmpeg ffmpeg; }
install_ffplay() { install_package ffmpeg ffmpeg; }

check_uv() {
    has uv || return 1
    uv --version | awk '{print $2}'
}
how_uv() {
    if [[ "$PM" == brew ]]; then
        echo "brew install uv"
    else
        echo "uv, from https://docs.astral.sh/uv/"
    fi
}
install_uv() {
    if [[ "$PM" == brew ]]; then
        run brew install uv
    else
        has curl || die "curl is needed to download uv"
        printf '+ curl https://astral.sh/uv/install.sh | sh\n'
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
}

# The plugins run on any Python that uv finds from PYTHON_MIN on, since vpipe's wheel
# uses the stable ABI: not only the version of .python-version, which is the
# development environment's. uv finds one, or installs one (it never downloads one
# to find it)
PYTHON_MIN=3.12
check_python() {
    has uv || return 1
    (cd "$REPO" && uv python find --show-version ">=$PYTHON_MIN" 2>/dev/null)
}
how_python() { echo "uv python install"; }
install_python() { (cd "$REPO" && run uv python install); }

check_clang() {
    has clang || return 1
    clang --version | head -n 1
}
how_clang() {
    if [[ "$OS" == macos ]]; then
        echo "xcode-select --install"
    else
        package_command clang clang
    fi
}
install_clang() {
    [[ "$OS" == macos ]] && install_cc
    install_package clang clang
}

# id|label|what it is for|required (1) or optional (0)
REQUIREMENTS=(
    "cc|C compiler|links the Rust code|1"
    "rust|Rust|builds the vpipe tools|1"
    "ffmpeg|ffmpeg|decodes videos for vpipe-source|1"
    "ffplay|ffplay|shows frames in vpipe-view|0"
)
if ((PLUGINS || DEV)); then
    REQUIREMENTS+=(
        "uv|uv|Python plugins and dev environment|1"
        "clang|clang|Tinygrad's CPU device (the GPUs don't need it)|0"
    )
fi
if ((PLUGINS)); then
    # After uv, which installs it
    REQUIREMENTS+=("python|Python|$PYTHON_MIN+, runs the plugins|1")
fi

# Prints one line per requirement and fills MISSING (required) and OPTIONAL
check_requirements() {
    MISSING=()
    OPTIONAL=()
    local entry id label why required found
    for entry in "${REQUIREMENTS[@]}"; do
        IFS='|' read -r id label why required <<<"$entry"
        if found="$(check_"$id")"; then
            printf '  [ok]       %-11s %s\n' "$label" "$found"
        elif ((required)); then
            printf '  [missing]  %-11s %s. Install: %s\n' "$label" "${found:-$why}" "$(how_"$id")"
            MISSING+=("$id")
        else
            printf '  [optional] %-11s %s. Install: %s\n' "$label" "${found:-$why}" "$(how_"$id")"
            OPTIONAL+=("$id")
        fi
    done
}

# --- Commands ---------------------------------------------------------------

uninstall() {
    local name removed=0
    for name in $(cli_binaries) $(retired_binaries); do
        if [[ -e "$BIN_DIR/$name" ]]; then
            remove_tool "$name"
            removed=$((removed + 1))
        fi
    done
    echo "Removed $removed tool(s) from $BIN_DIR."
    # uv knows where it linked the plugins' commands
    for name in $(installed_plugins); do
        run uv tool uninstall "$name"
    done
}

install_requirements() {
    local id
    for id in ${MISSING[@]+"${MISSING[@]}"}; do
        if ((NO_DEPS)); then
            die "missing requirements (--no-deps): install them as shown above"
        fi
        if [[ "$PM" == none && "$id" =~ ^(cc|ffmpeg)$ ]]; then
            die "install $id with your package manager, then run ./install.sh again"
        fi
        confirm "Install $id with: $(how_"$id")?" ||
            die "$id is required: install it with: $(how_"$id"), then run ./install.sh again"
        install_"$id"
        check_"$id" >/dev/null || die "$id still isn't usable after installing it"
    done
    for id in ${OPTIONAL[@]+"${OPTIONAL[@]}"}; do
        if ((!NO_DEPS)) && [[ "$PM" != none ]] && confirm "Install $id (optional) with: $(how_"$id")?"; then
            install_"$id"
        fi
    done
}

install_tools() {
    echo "Building the vpipe tools..."
    (cd "$REPO" && run cargo build --release --locked --package vpipe-cli)

    local install_cmd=(install -m 0755)
    if ! mkdir -p "$BIN_DIR" 2>/dev/null || [[ ! -w "$BIN_DIR" ]]; then
        confirm "$BIN_DIR isn't writable: install there with sudo?" ||
            die "$BIN_DIR isn't writable: choose another --prefix"
        as_root mkdir -p "$BIN_DIR"
        install_cmd=(as_root install -m 0755)
    fi
    local name
    for name in $(cli_binaries); do
        "${install_cmd[@]}" "$TARGET_DIR/release/$name" "$BIN_DIR/$name"
    done
    echo "Installed $(cli_binaries | tr '\n' ' ')into $BIN_DIR."
    for name in $(retired_binaries); do
        if [[ -e "$BIN_DIR/$name" ]]; then
            echo "Removing $name, an older tool, from $BIN_DIR."
            remove_tool "$name"
        fi
    done

    case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "Note: $BIN_DIR isn't on your PATH. Add it with: export PATH=\"$BIN_DIR:\$PATH\"" ;;
    esac
}

# Each plugin goes into an environment of its own, managed by uv (uv tool dir),
# like a plugin of the user's, and its command is linked into BIN_DIR next to the tools
install_plugins() {
    echo "Installing the Python plugins..."
    [[ -w "$BIN_DIR" ]] || die "$BIN_DIR isn't writable, which the plugins need: choose another --prefix"
    if installed_plugins | grep -qx vpipe; then
        run uv tool uninstall vpipe
    fi
    # vpipe comes from this checkout, as a wheel built once, for the Python that the
    # plugins' environments get (a plugin of the user's takes vpipe from Git instead).
    # Each plugin is rebuilt too: uv would reuse the wheel it cached at the first
    # install, since it rebuilds a folder only when its pyproject.toml changes
    local python wheels name
    python=$(check_python) || die "uv found no Python $PYTHON_MIN+ for the plugins: run uv python install"
    wheels=$(mktemp -d)
    (cd "$REPO" && run uv build --wheel --package vpipe --python "$python" --out-dir "$wheels")
    for name in $(plugin_names); do
        run env UV_TOOL_BIN_DIR="$BIN_DIR" uv tool install --force --python "$python" \
            --no-sources-package vpipe --with "$wheels"/vpipe-*.whl --reinstall-package vpipe \
            --reinstall-package "$name" "$REPO/plugins/$name"
    done
    rm -rf "$wheels"
    echo "Installed $(plugin_names | tr '\n' ' ')into $BIN_DIR."
}

setup_dev() {
    echo "Setting up the development environment..."
    (cd "$REPO" && run uv sync --dev && run uv run invoke build)
    echo "Done. Run the checks with: uv run invoke check"
}

if ((UNINSTALL)); then
    uninstall
    exit 0
fi

echo "vpipe requirements ($OS, package manager: $PM):"
check_requirements
if ((CHECK)); then
    ((${#MISSING[@]} == 0)) || exit 1
    exit 0
fi

install_requirements
install_tools
((PLUGINS)) && install_plugins
((DEV)) && setup_dev
exit 0
