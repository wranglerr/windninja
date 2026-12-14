# Contributing to WindNinja

Thank you for your interest in contributing to WindNinja! This document provides guidelines and instructions for contributing to this project.

## Getting Started

### Prerequisites
- C++17 compatible compiler (GCC, Clang, or MSVC)
- CMake (version 3.10 or higher)
- GDAL library
- Qt6 (for GUI components)
- OpenMP (for parallel processing)

### Building the Project
Follow the build steps for your environment here:
https://github.com/firelab/windninja/wiki

## Development Guidelines

### Linux development build (Arch / Omarchy)

Install the build dependencies (on Omarchy, `omarchy pkg add` can replace
`sudo pacman -S --needed`):

```bash
sudo pacman -S --needed base-devel cmake boost gdal netcdf shapelib qt6-base qt6-webengine qt6-webchannel qt6-positioning qt6-serialport
```

From the repository root, using CMake 3.21 or newer:

```bash
cmake --preset dev
cmake --build --preset dev --parallel 8
ctest --preset dev
export WINDNINJA_DATA="$PWD/data"
./debug/src/gui/WindNinja
# Or use the command-line application:
./debug/src/cli/WindNinja_cli --help
```

The `dev` preset builds the GUI, CLI, and core solver with debug symbols and
exports `debug/compile_commands.json` for editor tooling. It disables the optional
OpenFOAM solver and startup phone-home/THREDDS update requests. OpenFOAM requires
a separate runtime setup before enabling `NINJAFOAM`.

The test preset runs local tests; NOMADS download tests, slow tests, and CLI
configuration integration tests are excluded. Build artifacts stay in the ignored
`debug/` directory. Existing compiler warnings are still displayed.

For repeatable solver performance experiments and the separate GPU prototype, see
[research/README.md](research/README.md). Performance comparisons use the Release
`research-cpu` preset, not the Debug `dev` preset.

### Code Style
- Follow the existing code style and formatting conventions
- Use meaningful variable and function names
- Add comments for complex logic
- Ensure all new code compiles without warnings

### Testing
- Write unit test(s) for new contributions if appropriate
- Run full test suite in autotest/

### Commit Messages
- Write clear, descriptive commit messages
- Reference any related issues (e.g., "Fixes #123")
- Keep commits focused on a single change

### Pull Requests
1. Fork the repository and create a feature branch
2. Make your changes and test thoroughly
3. Ensure all existing tests pass
4. Submit a pull request with a clear description of changes
5. Be responsive to code review feedback

## Reporting Issues
- Use the issue tracker to report bugs or request features
- Include steps to reproduce for bug reports
- Provide system information (OS, compiler version, etc.)

## Questions?
Feel free to open an issue for any questions about contributing.
