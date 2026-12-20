#pragma once
// J1 mini fork, BLACK_COMPILE_ONLY probe only: stands in for the image_symbols.h the recompiler writes into
// generated/game, so the host and SDK runtime sources can be compile-checked for armeabi-v7a before any
// default.xbe exists. Every guest address is 0; nothing built against this header may run.
// 85 distinct SYM(...) names are used across native/ and src/ (counted 20/12/2026).
#define SYM(name) (0u)
// The SDK runtime also references some symbols directly as SYM_<Name> instead of SYM(<Name>)
// (found by the probe in run 3: runtime/media/bink.cpp). Same stub spirit: guest address 0.
// SYM_D3DDevice_* are not here: src/d3d/d3d8.cpp already defines them under #ifndef guards.
// Other SYM_<Name> may still hide in SDK sources not in this repo; the probe will name them.
#define SYM_BinkWait (0u)
#define SYM_BinkDoFrame (0u)
#define SYM_BinkNextFrame (0u)
#define SYM_BinkClose (0u)
#define SYM_BinkOpen (0u)
#define SYM_BinkSetSoundSystem (0u)
#define SYM_BinkSetSoundOnOff (0u)
