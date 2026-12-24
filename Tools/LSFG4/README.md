# LSFG 4 converter

`scripts/make-lsfg4.sh` turns the frame generation shaders of your own `Lossless.dll` into Metal source on your Mac.
This folder holds no Lossless Scaling code. Do not commit or share the DLL or the generated pack.

From [FGNG](https://github.com/Swordpdf/ps5-fgng) by bsk193 and Sword, GPL-3.0-or-later:

- `dxbc2glsl.js`: unchanged, `docs/builder/dxbc2glsl.js`.
- `graphs/`: pass graphs from `docs/builder/lsfg4-data.js`. Shader lines carry Metal function names and group sizes.
- `shaders.sha256` and `formats.txt`: check sums and output formats from the same file.

`convert.js` is Rum's: it reads the DLL as data, checks each shader and rewrites the GLSL as Metal.
