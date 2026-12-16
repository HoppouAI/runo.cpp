#pragma once

#include "sheetsage/events.h"
#include "sheetsage/model.h"

#include <vector>

namespace yue2::sheetsage {

// per frame scores of one window, each [frames][size], empty when the model has no head for it
struct FrameTables {
    int                frames = 0;
    std::vector<float> root, bass, quality, key, meter, key_boundary, downbeat;
};

// runs the refined heads on a window: adds the bar facts to the decoder memory and fills the tables
void refine_window(const Model & model, const std::vector<std::vector<float>> & features, int frames, std::vector<float> & memory,
                   int n_memory, FrameTables & tables);

// moves the decoder's logits by what the heads hear at the time the sequence has reached
class Rescorer {
  public:
    Rescorer(const Model & model, const FrameTables & tables, const std::vector<int> & prefix);
    void apply(std::vector<float> & logits, std::vector<uint8_t> & allowed, const GrammarState & state) const;
    void update(int token);

  private:
    float weight(const char * term) const;

    const Model &       model_;
    const Vocab &       v_;
    const FrameTables & t_;
    int                 now_           = 0;
    int                 active_meter_  = -1;
    bool                meter_changed_ = false;
    bool                key_seen_      = false;
};

}  // namespace yue2::sheetsage
