# GPUBench Installation Guide

This document describes how to build and install GPUBench on your system.

## Prerequisites

- **CMake 3.28+** and Ninja / Make / MSBuild
- **C++23 Compiler**: GCC 13+, Clang 17+, or MSVC 19.38+ (Visual Studio 2022 17.8+)
- **Vulkan (Primary Backend)**: Vulkan SDK 1.4+ with `glslc`, `slangc` (`shader-slang` / Vulkan SDK), and `spirv-as`
- **SDL3** (for `gpubench-gui`, auto-fetched by CMake if not present on system)
- **ROCm/HIP (`GPUBENCH_ENABLE_ROCM=ON` by default)**: AMD ROCm 6.4–10.2+ with HIP/HIPRTC support (dynamically loaded via `dlopen` with zero hard runtime link dependency; disable with `-DGPUBENCH_ENABLE_ROCM=OFF`)
- **Optional OpenCL (`-DGPUBENCH_ENABLE_OPENCL=ON`, soft-disabled by default)**: OpenCL 3.0 headers & ICD loader

## Building from Source

### 1. Clone and Configure

```bash
git clone <repository-url>
cd GPUBench
mkdir build && cd build
```

### 2. Configure with CMake

**Linux (default prefix: /usr/local):**
```bash
cmake ..
```

**Linux (custom prefix):**
```bash
cmake .. -DCMAKE_INSTALL_PREFIX=/path/to/install
```

**Windows:**
```bash
cmake .. -DCMAKE_INSTALL_PREFIX="C:\Program Files\GPUBench"
```

### 3. Build

```bash
make -j$(( (n = $(nproc) - 4) > 8 ? n : 8 ))
```

On Windows, use:
```bash
cmake --build . --config Release
```

### 4. Install

**Linux (from the build directory):**
```bash
sudo make install
```

**Windows (run as Administrator from the build directory):**
```bash
cmake --build . --target install --config Release
```

**Note:** All commands in steps 2-4 should be run from the `build` directory.

## Installation Structure

The installation creates the following structure:

```
<PREFIX>/
├── bin/
│   ├── gpubench                    # CLI benchmark executable
│   └── gpubench-gui                # Workstation Profiler GUI executable
└── share/
    ├── applications/
    │   └── io.github.soddentrough.gpubench.desktop
    ├── bash-completion/completions/
    │   ├── gpubench
    │   └── gpubench-gui
    ├── doc/gpubench/
    │   ├── LICENSE
    │   ├── README.md
    │   └── THIRD_PARTY_NOTICES.md
    ├── fish/vendor_completions.d/
    │   ├── gpubench.fish
    │   └── gpubench-gui.fish
    ├── gpubench/
    │   ├── assets/thumbnails/      # Pre-rendered GUI tooltip preview thumbnails (*.png)
    │   ├── models/                 # Canonical glTF 3D scenes (sponza.glb, toycar.glb)
    │   └── kernels/
    │       ├── vulkan/             # Compiled SPIR-V shaders (*.spv)
    │       ├── opencl/             # OpenCL source files (*.cl)
    │       └── rocm/               # Compiled HIP fat binaries (*.co)
    ├── icons/hicolor/*/apps/
    │   └── io.github.soddentrough.gpubench.png
    ├── man/man1/
    │   ├── gpubench.1
    │   └── gpubench-gui.1
    ├── metainfo/
    │   └── io.github.soddentrough.gpubench.metainfo.xml
    ├── pixmaps/
    │   └── gpubench.png
    └── zsh/site-functions/
        ├── _gpubench
        └── _gpubench-gui
```

### Default Prefixes

- **Linux**: `/usr/local` (or `/usr` in distribution packages)
- **Windows**: `C:\Program Files\GPUBench`

## Running GPUBench

After installation, you can run GPUBench from anywhere:

```bash
# List available benchmarks
gpubench --list-benchmarks

# Run all benchmarks
gpubench

# Run specific benchmarks
gpubench -b FP32,FP64

# List available devices
gpubench --list-devices

# Run on a specific device
gpubench -d 0 -b FP32

# Launch the interactive GUI
gpubench-gui
```

## Kernel Path Resolution

GPUBench (`KernelPath::find()`) searches for kernel files in the following order:

1. **Environment variable** `GPUBENCH_KERNEL_PATH` (if set)
2. **Relative to executable**: `<exe_dir>/../share/gpubench/kernels`, `<exe_dir>/kernels`, `<exe_dir>/../kernels`, and `<exe_dir>/../../kernels`
3. **Configured install prefix**: `<CMAKE_INSTALL_PREFIX>/share/gpubench/kernels`
4. **Development / working-directory fallbacks**: `./kernels`, `../kernels`, `./share/gpubench/kernels`, and `../share/gpubench/kernels`

### Using Custom Kernel Path

You can override the kernel path using an environment variable:

```bash
export GPUBENCH_KERNEL_PATH=/custom/path/to/kernels
gpubench -b FP32
```

This is useful for:
- Testing modified kernels
- Running from a non-standard installation
- Development and debugging

## Uninstalling

To uninstall GPUBench:

**Linux:**
```bash
cd build
sudo cmake --build . --target uninstall   # or: sudo make uninstall
```

Or manually remove:
```bash
sudo rm /usr/local/bin/gpubench /usr/local/bin/gpubench-gui
sudo rm -rf /usr/local/share/gpubench
```

**Windows:**
Delete the installation directory:
```
C:\Program Files\GPUBench
```

## Development Build

For development, you can build without installing:

```bash
mkdir build && cd build
cmake ..
make -j$(( (n = $(nproc) - 4) > 8 ? n : 8 ))
./gpubench --list-benchmarks
```

The binary will automatically use the `./kernels` directory in the source tree.

## Troubleshooting

### "Could not find kernel directory" error

If you see this warning, GPUBench couldn't locate the kernel files. Check:
1. The binary is installed correctly
2. Kernel files exist in `<PREFIX>/share/gpubench/kernels`
3. Try setting `GPUBENCH_KERNEL_PATH` environment variable

### Build Fails with "Cannot find Vulkan/OpenCL/ROCm"

Ensure at least one compute backend is installed:
- **Vulkan**: Install Vulkan SDK from https://vulkan.lunarg.com/
- **OpenCL**: Install OpenCL development packages (e.g., `ocl-icd-opencl-dev` on Debian/Ubuntu)
- **ROCm**: Install AMD ROCm from https://rocm.docs.amd.com/

### Permission Denied During Installation

On Linux, use `sudo` for system-wide installation:
```bash
sudo make install
```

Or use a prefix in your home directory:
```bash
cmake .. -DCMAKE_INSTALL_PREFIX=$HOME/.local
make install
```

Then add `$HOME/.local/bin` to your PATH.

## Platform-Specific Notes

### Linux
- Recommended prefix: `/usr/local` or `$HOME/.local`
- May need to add installation directory to PATH
- No special requirements

### Windows
- Recommended prefix: `C:\Program Files\GPUBench`
- Requires Administrator privileges for installation
- Add installation directory to system PATH for easy access

## Building with Specific Backends & Build Options

By default, CMake builds both the primary **Vulkan 1.4** backend (with Slang shader compilation enabled) and the **ROCm/HIP** backend (`GPUBENCH_ENABLE_ROCM=ON`), while keeping optional OpenCL off:

```bash
# Default Vulkan + ROCm build with warnings treated as errors
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPUBENCH_WERROR=ON

# Optionally enable OpenCL or disable ROCm/HIP
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGPUBENCH_ENABLE_OPENCL=ON -DGPUBENCH_ENABLE_ROCM=OFF
```

## Creating Distribution Packages

### Windows Packages

GPUBench supports creating pre-packaged Windows binaries and installers. See `packaging/windows/README.md` for detailed instructions.

**Quick start:**

```powershell
# Automated build script (recommended)
.\packaging\windows\build_package.ps1

# Or manually:
mkdir build-release
cd build-release
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="GPUBench"
cmake --build . --config Release

# Create ZIP package
cpack -G ZIP -C Release

# Create NSIS installer (requires NSIS)
cpack -G NSIS -C Release
```

**Output:**
- `GPUBench-1.0.0-win64.zip` - Portable ZIP archive
- `GPUBench-1.0.0-win64.exe` - NSIS installer (if NSIS is installed)

### Linux Packages

GPUBench supports creating DEB and RPM packages:

```bash
mkdir build-release
cd build-release
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build .

# Create all packages (DEB, RPM, TGZ)
cmake --build . --target package_linux

# Or create packages individually:
cpack -G DEB  # Debian/Ubuntu
cpack -G RPM  # Fedora/RHEL (or cmake --build . --target package_rpm)
cpack -G TGZ  # Tarball
```

**Output:**
- `GPUBench-1.0.0-Linux.deb`
- `GPUBench-1.0.0-Linux.rpm`
- `GPUBench-1.0.0-Linux.tar.gz`

### macOS Packages

```bash
mkdir build-release
cd build-release
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build .

# Create DMG installer
cpack -G DragNDrop

# Create tarball
cpack -G TGZ
```

For more information on packaging, see:
- Windows packaging: `packaging/windows/README.md`
- CPack documentation: https://cmake.org/cmake/help/latest/module/CPack.html
