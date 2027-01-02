#include "service/results.h"

namespace yue2 {

std::string base64_encode(const uint8_t * data, size_t size) {
    static const char * tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string         out;
    out.reserve((size + 2) / 3 * 4);
    for (size_t i = 0; i < size; i += 3) {
        uint32_t v = (uint32_t) data[i] << 16;
        if (i + 1 < size) v |= (uint32_t) data[i + 1] << 8;
        if (i + 2 < size) v |= data[i + 2];
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(i + 1 < size ? tbl[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < size ? tbl[v & 63] : '=');
    }
    return out;
}

nlohmann::json transcription_json(const sheetsage::Transcription & result, const sheetsage::ExportResult & exported) {
    nlohmann::json labs = nlohmann::json::object(), midis = nlohmann::json::object();
    for (auto & kv : exported.labs) labs[kv.first] = kv.second;
    for (auto & kv : exported.midis) midis[kv.first] = base64_encode(kv.second);
    nlohmann::json events = nlohmann::json::parse(exported.events_json, nullptr, false);
    return { { "abc", exported.abc },
             { "abc_error", exported.abc_error },
             { "duration_seconds", result.duration_seconds },
             { "elapsed_seconds", result.elapsed_seconds },
             { "events", events.is_discarded() ? nlohmann::json::object() : events },
             { "labs", labs },
             { "midis", midis },
             { "playback", nlohmann::json::parse(exported.playback_json, nullptr, false) },
             { "stats",
               { { "events", result.events.size() },
                 { "melody_notes", exported.melody_notes },
                 { "vocal_notes", exported.vocal_notes },
                 { "instrumental_notes", exported.instrumental_notes },
                 { "abc_measures", exported.abc_measures },
                 { "windows", result.windows.size() } } },
             { "diagnostics", exported.diagnostics },
             { "warnings", result.warnings } };
}

bool TranscribeRequest::parse(const nlohmann::json & j, std::string * err) {
    if (!j.is_object()) {
        if (err) *err = "transcribe options must be a json object";
        return false;
    }
    options.melody_only       = j.value("melody_only", false);
    options.max_seconds       = j.value("max_seconds", 0.0);
    options.overlap_seconds   = j.value("overlap_seconds", 200.0);
    options.lookahead_seconds = j.value("lookahead_seconds", 100.0);
    options.model             = j.value("model", std::string());
    if (options.overlap_seconds < 0 || options.overlap_seconds >= 300 || options.lookahead_seconds < 0 || options.lookahead_seconds > options.overlap_seconds) {
        if (err) *err = "overlap_seconds must be in [0, 300) and lookahead_seconds in [0, overlap_seconds]";
        return false;
    }
    if (j.contains("grid") && j["grid"].is_object()) {
        const nlohmann::json & g = j["grid"];
        options.grid.bpm     = g.value("bpm", 0.0);
        options.grid.beats   = g.value("beats", 4);
        options.grid.seconds = g.value("seconds", 0.0);
        options.grid.key     = g.value("key", std::string());
        std::string key, why;
        if (options.grid.bpm < 20 || options.grid.bpm > 400 || options.grid.beats < 1 || options.grid.beats > 16 || options.grid.seconds < 0 ||
            (!options.grid.key.empty() && !sheetsage::key_symbol_to_abc(options.grid.key, key, &why))) {
            if (err) *err = "grid needs a bpm of 20 to 400, 1 to 16 beats and a key like A:minor";
            return false;
        }
    }
    return true;
}

}  // namespace yue2
