#pragma once

#include "sheetsage/notation.h"
#include "sheetsage/transcribe.h"

#include <map>
#include <string>
#include <vector>

namespace yue2::sheetsage {

struct MidiTrack {
    std::string           name;
    int                   program = 0;
    std::vector<MidiNote> notes;
    int                   velocity = 100;
};

std::string midi_bytes(const std::vector<MidiTrack> & tracks);
std::vector<int> chord_pitches(const std::string & label);

struct ExportResult {
    std::string                        abc;        // empty when abc_error is set
    std::string                        abc_error;
    std::string                        events_json;
    std::string                        playback_json;
    std::map<std::string, std::string> labs;      // name -> tsv text (without .lab)
    std::map<std::string, std::string> midis;     // name -> smf bytes (without .mid)
    std::vector<std::string>           diagnostics;
    int                                melody_notes = 0, vocal_notes = 0, instrumental_notes = 0, abc_measures = 0;
};

ExportResult export_transcription(const Transcription & result, const Vocab & vocab, bool melody_only, const KnownGrid & grid = {});

bool write_export(const ExportResult & exported, const std::string & dir, std::string * err);

std::string event_field_text(const Event & event, const Vocab & vocab);

}  // namespace yue2::sheetsage
