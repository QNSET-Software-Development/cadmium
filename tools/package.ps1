# Builds the files of a GitHub release: Cadmium as one executable that needs nothing else (C runtime
# linked in), and the licenses of what is in it. Nothing is uploaded.
#
#   pwsh tools/package.ps1
#   pwsh tools/package.ps1 -SkipBuild     # packages what was built last
#
# Output: release\Cadmium.exe and release\THIRD-PARTY-NOTICES.txt, and in release\symbols what names the
# functions in a crash report (put cadmium.pdb beside the executable to read one). Not in git.
param([switch]$SkipBuild)
$ErrorActionPreference = "Stop"
$root = Resolve-Path "$PSScriptRoot\.."
Push-Location $root
try {
    $build = (git rev-parse --short HEAD).Trim()
    if (git status --porcelain --untracked-files=no) { $build += "-dirty" }
    # (A folder of its own: linking the C runtime in would undo what other builds made.)
    $targetDir = "target\package-build"
    if (-not $SkipBuild) {
        $env:CARGO_TARGET_DIR = $targetDir
        # Messages of the program name source files: not where they are on this computer.
        $cargo = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { "$env:USERPROFILE\.cargo" }
        $sysroot = (rustc --print sysroot).Trim()
        $flags = @(
            "-Ctarget-feature=+crt-static"
            "-Clink-arg=/PDBALTPATH:%_PDB%"
            "--remap-path-prefix=$env:USERPROFILE=home"
            "--remap-path-prefix=$cargo=cargo"
            "--remap-path-prefix=$sysroot=rust"
            "--remap-path-prefix=$root=cadmium"
        )
        $env:CARGO_ENCODED_RUSTFLAGS = $flags -join [char]0x1f
        $env:CADMIUM_BUILD = $build
        try {
            cargo build --offline --locked -p cadmium-app --profile dist --bin cadmium
            if ($LASTEXITCODE -ne 0) { throw "build failed" }
        }
        finally {
            Remove-Item Env:CARGO_TARGET_DIR, Env:CARGO_ENCODED_RUSTFLAGS, Env:CADMIUM_BUILD
        }
    }
    $exe = "$targetDir\dist\cadmium.exe"
    $inside = [System.Text.Encoding]::Latin1.GetString([System.IO.File]::ReadAllBytes((Resolve-Path $exe)))
    foreach ($private in $env:USERPROFILE, "Users\$env:USERNAME", "Users/$env:USERNAME") {
        if ($inside.Contains($private, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "the program names a folder of this computer's user ($private)"
        }
    }
    New-Item -ItemType Directory -Force "release\symbols" | Out-Null
    Copy-Item $exe "release\Cadmium.exe"
    Copy-Item "$targetDir\dist\cadmium.pdb" "release\symbols"
    python -X utf8 tools/third_party_notices.py "release\THIRD-PARTY-NOTICES.txt"
    if ($LASTEXITCODE -ne 0) { throw "notices failed" }
    foreach ($file in "release\Cadmium.exe", "release\THIRD-PARTY-NOTICES.txt") {
        "{0}  {1:N1} MB  SHA-256 {2}" -f $file, ((Get-Item $file).Length / 1MB), (Get-FileHash $file).Hash
    }
}
finally {
    Pop-Location
}
