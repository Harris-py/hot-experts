#!/bin/bash
# Run on macOS (not in a VM): ./capture-env.sh  → writes env.txt
cd "$(dirname "$0")"
{
echo "# Captured $(date)"
echo "## macOS"; sw_vers
echo "## CPU"; sysctl -n machdep.cpu.brand_string; sysctl -n hw.physicalcpu hw.logicalcpu
echo "## RAM (bytes)"; sysctl -n hw.memsize
echo "## GPUs"; system_profiler SPDisplaysDataType | grep -E "Chipset Model|VRAM|Metal|Vendor"
echo "## llama.cpp"; git -C ../llama.cpp log -1 --format='%H %cd %s'
echo "## Vulkan / MoltenVK"
command -v vulkaninfo >/dev/null && vulkaninfo --summary 2>/dev/null | grep -E "apiVersion|driverVersion|deviceName|driverName|driverInfo"
ls /usr/local/lib | grep -i molten
brew list --versions molten-vk vulkan-loader vulkan-headers shaderc 2>/dev/null
echo "## Build flags (build-vk)"
grep -E "^(GGML_VULKAN|GGML_METAL|CMAKE_BUILD_TYPE)[:=]" ../llama.cpp/build-vk/CMakeCache.txt
} > env.txt 2>&1
echo "wrote env.txt"
