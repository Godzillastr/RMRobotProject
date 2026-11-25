#!/usr/bin/env bash
# Rebuild the bundled Linux x86_64 / CPython 3.12 binding.
set -euo pipefail
unset PYTHONPATH PYTHONHOME
package_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
project_dir="$(cd -- "$package_dir/../.." && pwd)"
binary_dir="$package_dir/linux_x64"
mkdir -p "$binary_dir"
python_bin="$project_dir/.venv/bin/python"
"$python_bin" -I -c 'import platform, sys; assert sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12) and sys.platform == "linux" and platform.machine() == "x86_64", "Build requires Linux x86_64 / CPython 3.12"'
build_dir="$(mktemp -d /tmp/frrobot-orbbec-build.XXXXXX)"
trap 'rm -rf -- "$build_dir"' EXIT
"$python_bin" -I -m venv "$build_dir/tools"
"$build_dir/tools/bin/python" -I -m pip install 'pybind11==2.13.6'
git clone --depth 1 --branch v1.3.4 https://github.com/orbbec/pyorbbecsdk.git "$build_dir/source"
test "$(git -C "$build_dir/source" rev-parse HEAD)" = 7c8328700110b17ede015ea84b464997a9968744
# Remove the upstream absolute install path; load adjacent vendor libraries.
"$python_bin" -I - "$build_dir/source/CMakeLists.txt" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text().replace('set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)',
                          'set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)')
s = s.replace('set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")',
              'set(CMAKE_INSTALL_RPATH "$ORIGIN")')
p.write_text(s)
PY
pybind_dir="$("$build_dir/tools/bin/python" -I -m pybind11 --cmakedir)"
cmake -S "$build_dir/source" -B "$build_dir/build" \
    -DPython3_EXECUTABLE="$python_bin" -Dpybind11_DIR="$pybind_dir" -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$build_dir/build" -j2
cmake --install "$build_dir/build"
cp -a "$build_dir/source/install/lib/"*.so* "$binary_dir/"
cp "$build_dir/source/LICENSE" "$package_dir/LICENSE"
cd -- "$binary_dir"
sha256sum ./*.so* > SHA256SUMS
cd -- "$project_dir"
"$python_bin" -I -c 'import sys; sys.path.insert(0, "."); from vendor.orbbec import sdk; print(sdk.__file__)'
