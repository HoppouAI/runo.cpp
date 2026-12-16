#pragma once

#include "service/service.h"

#include <string>

namespace yue2 {

std::string base64_encode(const uint8_t * data, size_t size);
inline std::string base64_encode(const std::string & s) {
    return base64_encode((const uint8_t *) s.data(), s.size());
}

// full transcription document: abc, events, labs, playback, base64 midis and stats
nlohmann::json transcription_json(const sheetsage::Transcription & result, const sheetsage::ExportResult & exported);

struct TranscribeRequest {
    sheetsage::TranscribeOptions options;
    bool                         parse(const nlohmann::json & j, std::string * err);
};

}  // namespace yue2
