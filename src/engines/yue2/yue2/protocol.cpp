#include "yue2/protocol.h"

namespace yue2 {

namespace proto {

const char * instruction(Cot cot) {
    switch (cot) {
        case Cot::Off:    return "Generate music with codec tokens from the given conditions.";
        case Cot::Melody: return "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.";
        case Cot::Full:   return "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.";
    }
    return "";
}

const char * cot_name(Cot cot) {
    switch (cot) {
        case Cot::Off:    return "off";
        case Cot::Melody: return "melody";
        case Cot::Full:   return "full";
    }
    return "full";
}

bool parse_cot(const std::string & text, Cot & out) {
    if (text == "off") {
        out = Cot::Off;
    } else if (text == "melody") {
        out = Cot::Melody;
    } else if (text == "full" || text.empty()) {
        out = Cot::Full;
    } else {
        return false;
    }
    return true;
}

}  // namespace proto

std::string SongRequest::prompt_text() const {
    return std::string(proto::instruction(cot)) + "\n[Tags]\n" + style + "\n[Lyrics]\n" + lyrics + "\n";
}

}  // namespace yue2
