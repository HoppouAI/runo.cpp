#pragma once
// separate-ready.h: how a splitter tells which part of its stems is final

#include <functional>

// reads finished samples of a stem at the model rate into planar [2][n]
typedef std::function<void(int stem, int from, int n, float * dst)> SepPeek;
// everything before sample ready is final
typedef std::function<void(int ready, const SepPeek & peek)> SepReady;
