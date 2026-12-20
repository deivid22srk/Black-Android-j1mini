#pragma once
// J1 mini fork, BLACK_COMPILE_ONLY probe only: stands in for the image_symbols.h the recompiler writes into
// generated/game, so the host and SDK runtime sources can be compile-checked for armeabi-v7a before any
// default.xbe exists. Every guest address is 0; nothing built against this header may run.
// 85 distinct SYM(...) names are used across native/ and src/ (counted 20/12/2026).
#define SYM(name) (0u)
