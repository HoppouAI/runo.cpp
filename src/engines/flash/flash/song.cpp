// stage protocol ported from acemusic/lm/stages.py, contract.py, conditions.py and timeline.py (Apache-2.0)
#include "flash/song.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace flash {

namespace {

constexpr int    CONTEXT_TOKENS    = 24576;
constexpr int    MUSIC_RATE        = 25;
constexpr int    MUSIC_VOCAB       = 32768;
constexpr double MAX_DURATION      = 600;
constexpr double MIN_AUTO_DURATION = 30;
constexpr uint64_t RETRY_STRIDE    = 1000003;
constexpr int    WIN_CONTEXT       = 256;
constexpr int    WIN_HOP           = 512;

const char * SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
const char * PLAN_FIELDS[] = { "bpm", "caption", "duration", "keyscale", "language", "timesignature" };

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("cancelled") {}
};

std::string trim(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char) s[a])) a++;
    while (b > a && isspace((unsigned char) s[b - 1])) b--;
    return s.substr(a, b - a);
}

std::string g15(double v) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.15g", v);
    return buf;
}

bool starts_with(const std::string & s, const std::string & p) {
    return s.compare(0, p.size(), p) == 0;
}

bool ends_with(const std::string & s, const std::string & p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

std::vector<std::string> split_lines(const std::string & s) {
    std::vector<std::string> out;
    size_t start = 0;
    for (;;) {
        size_t nl = s.find('\n', start);
        if (nl == std::string::npos) {
            out.push_back(s.substr(start));
            break;
        }
        out.push_back(s.substr(start, nl - start));
        start = nl + 1;
    }
    return out;
}

// python str slicing counts code points, not bytes
std::string utf8_prefix(const std::string & s, size_t chars) {
    size_t count = 0, i = 0;
    while (i < s.size()) {
        if (count == chars) return s.substr(0, i);
        unsigned char c = (unsigned char) s[i];
        i += c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        count++;
    }
    return s;
}

bool tag_only_line(const std::string & line) {
    size_t i = 0, groups = 0;
    while (i < line.size()) {
        if (isspace((unsigned char) line[i])) {
            i++;
            continue;
        }
        if (line[i] != '[') return false;
        size_t close = line.find(']', i + 1);
        if (close == std::string::npos || close == i + 1) return false;
        groups++;
        i = close + 1;
    }
    return groups > 0;
}

bool is_instrumental_lyric(const std::string & text) {
    for (const std::string & raw : split_lines(text)) {
        std::string line = trim(raw);
        if (line.empty() || tag_only_line(line)) continue;
        return false;
    }
    return true;
}

std::string normalize_newlines(std::string s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\r') {
            out += '\n';
            if (i + 1 < s.size() && s[i + 1] == '\n') i++;
        } else {
            out += s[i];
        }
    }
    return out;
}

std::string prepare_user_prompt(const std::string & caption_in, const std::string & lyrics_in) {
    std::string caption = trim(caption_in);
    if (caption.empty()) throw std::runtime_error("the caption cannot be empty");
    std::string lyrics;
    auto        lines = split_lines(normalize_newlines(lyrics_in));
    for (size_t i = 0; i < lines.size(); i++) {
        if (i) lyrics += "\n";
        lyrics += trim(lines[i]);
    }
    if (is_instrumental_lyric(lyrics)) lyrics = "[Instrumental]";
    return utf8_prefix("# Caption\n" + caption + "\n\n# Lyric\n" + lyrics + "\n", 4096);
}

std::string build_chat_prompt(const std::string & user, const std::string & prior = "") {
    return std::string("<|im_start|>system\n") + SYSTEM_PROMPT + "<|im_end|>\n" + prior + "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
}

// the source as an answered turn, music tokens left out like the hosted demo's chat history
static std::string prior_turn(const SongRequest & req, const SongRequest::PriorTurn & p, const std::vector<int> & tokens) {
    if (trim(p.score).empty()) return "";
    const std::string caption = trim(p.caption).empty() ? req.caption : p.caption;
    std::string plan = trim(p.plan);
    if (plan.find("<think>") == std::string::npos) plan = "<think>\n" + plan + "\n</think>";
    std::string music;
    if (!tokens.empty()) {
        music = "\n\n";
        char tok[16];
        for (int t : tokens) {
            snprintf(tok, sizeof tok, "<|%05d|>", t);
            music += tok;
        }
    }
    return "<|im_start|>user\n" + prepare_user_prompt(caption, p.lyrics) + "\n\n# Reference\nnone\nuse_abc: true<|im_end|>\n<|im_start|>assistant\n" + plan + "\n<abc>\n" + trim(p.score) + "\n</abc>" + music + "<|im_end|>\n";
}

std::string build_prior_turn(const SongRequest & req) {
    std::string out;
    for (auto & p : req.priors) out += prior_turn(req, p, {});
    return out + prior_turn(req, { req.prior_caption, req.prior_lyrics, req.prior_plan, req.prior_score }, req.prior_music);
}

// the longest earlier score, the new one is planned about that long
static std::string longest_prior_score(const SongRequest & req) {
    std::string best = req.prior_score;
    for (auto & p : req.priors)
        if (p.score.size() > best.size()) best = p.score;
    return best;
}

struct PlanField {
    size_t      start;
    std::string key, value;
};

// fields that start a line, like (?m)^([a-z_]+):(.*)$
std::vector<PlanField> plan_fields(const std::string & text) {
    std::vector<PlanField> out;
    size_t                 pos = 0;
    while (pos <= text.size()) {
        size_t      nl   = text.find('\n', pos);
        std::string line = text.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        size_t      k    = 0;
        while (k < line.size() && (islower((unsigned char) line[k]) || line[k] == '_')) k++;
        if (k > 0 && k < line.size() && line[k] == ':') out.push_back({ pos, line.substr(0, k), trim(line.substr(k + 1)) });
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return out;
}

int plan_order(const std::string & key) {
    for (int i = 0; i < 6; i++) {
        if (key == PLAN_FIELDS[i]) return i;
    }
    return -1;
}

std::string one_line(const std::string & s) {
    std::string out;
    for (char c : trim(s)) {
        if (isspace((unsigned char) c)) {
            if (!out.empty() && out.back() != ' ') out += ' ';
        } else {
            out += c;
        }
    }
    return out;
}

// the caption the way the plans were dumped: plain or single quoted, folded past 80 columns with a 2 space indent
std::string yaml_caption(const std::string & caption) {
    std::string text  = one_line(caption);
    std::string low   = text;
    for (char & c : low) c = (char) tolower((unsigned char) c);
    bool quote = text.empty() || strchr("-?:,[]{}#&*!|>'\"%@`", text[0]) || text.back() == ':' || text.find(": ") != std::string::npos ||
                 text.find(" #") != std::string::npos || text.find_first_not_of("0123456789.+-eE_") == std::string::npos;
    for (const char * word : { "true", "false", "yes", "no", "on", "off", "null", "~" }) quote = quote || low == word;
    if (quote) {
        std::string q = "'";
        for (char c : text) q += c == '\'' ? std::string("''") : std::string(1, c);
        text = q + "'";
    }
    std::string out;
    size_t      column = strlen("caption: ");
    for (size_t i = 0; i < text.size(); i++) {
        bool inner = i > (quote ? 1u : 0u) && i + 1 < text.size();
        if (text[i] == ' ' && column > 80 && inner) {
            out    += "\n  ";
            column  = 2;
            continue;
        }
        out += text[i];
        if (((unsigned char) text[i] & 0xC0) != 0x80) column++;
    }
    return out;
}

// the kept caption plus the start of the next field, or the lm carries on writing the caption
std::string caption_lock(const std::map<std::string, std::string> & given) {
    auto d = given.find("duration");
    return "caption: " + given.at("caption") + "\n" + (d == given.end() ? std::string("duration:") : "duration: " + d->second + "\n");
}

// where the plan departs from the given values, cut there with the given value written in
std::optional<std::string> given_plan_prefix(const std::string & text, const std::map<std::string, std::string> & given) {
    auto fields = plan_fields(text);
    for (const char * key : PLAN_FIELDS) {
        auto g = given.find(key);
        if (g == given.end()) continue;
        const PlanField * written = nullptr;
        size_t            next    = text.find("</think>");
        for (auto & f : fields) {
            if (written) {
                next = f.start;
                break;
            }
            if (f.key == key) written = &f;
        }
        // the caption folds over several lines, so its whole block has to match
        const bool folded = std::string(key) == "caption";
        if (written && !folded && written->value == g->second) continue;
        if (written && folded && next != std::string::npos && text.substr(written->start, next - written->start) == "caption: " + g->second + "\n") continue;
        size_t cut;
        if (written) {
            cut = written->start;
        } else {
            cut = std::string::npos;
            for (auto & f : fields) {
                int order = plan_order(f.key);
                if (order >= 0 && order > plan_order(key)) cut = std::min(cut, f.start);
            }
            if (cut == std::string::npos) cut = text.find("</think>");
        }
        return text.substr(0, cut) + (folded ? caption_lock(given) : std::string(key) + ": " + g->second + "\n");
    }
    return std::nullopt;
}

std::string unquote(std::string v) {
    const bool single = v.size() >= 2 && v.front() == '\'' && v.back() == '\'';
    if (single || (v.size() >= 2 && v.front() == '"' && v.back() == '"')) v = v.substr(1, v.size() - 2);
    for (size_t at = 0; single && (at = v.find("''", at)) != std::string::npos; at++) v.erase(at, 1);
    return v;
}

// a small reader for the plan's flat yaml, folded continuation lines join with a space
std::map<std::string, std::string> parse_plan(const std::string & plan) {
    std::string body = plan;
    for (const char * tag : { "<think>", "</think>" }) {
        size_t at;
        while ((at = body.find(tag)) != std::string::npos) body.erase(at, strlen(tag));
    }
    std::map<std::string, std::string> raw;
    std::string                        current;
    bool                               any = false;
    for (const std::string & line : split_lines(trim(body))) {
        if (line.empty()) continue;
        if (!isspace((unsigned char) line[0])) {
            size_t colon = line.find(':');
            size_t k     = 0;
            while (k < line.size() && (isalnum((unsigned char) line[k]) || line[k] == '_')) k++;
            if (colon == std::string::npos || colon != k || k == 0) throw std::runtime_error("the plan is not valid yaml");
            current      = line.substr(0, k);
            raw[current] = trim(line.substr(k + 1));
            any          = true;
        } else if (!current.empty()) {
            std::string more = trim(line);
            raw[current]     = raw[current].empty() ? more : raw[current] + " " + more;
        }
    }
    if (!any) throw std::runtime_error("the plan has no fields");
    std::map<std::string, std::string> out;
    for (const char * key : { "caption", "bpm", "keyscale", "timesignature", "duration", "language" }) {
        auto it = raw.find(key);
        if (it == raw.end()) continue;
        std::string v = unquote(it->second);
        if (v.empty() || v == "N/A" || v == "~" || v == "null") continue;
        if (std::string(key) == "caption") {
            std::string low = v;
            for (char & c : low) c = (char) tolower((unsigned char) c);
            if (low == "n/a" || low == "none" || low == "null") continue;
        }
        out[key] = v;
    }
    return out;
}

double plan_duration(const std::map<std::string, std::string> & meta) {
    auto it = meta.find("duration");
    if (it == meta.end()) throw std::runtime_error("the plan has no duration");
    char * end   = nullptr;
    double value = strtod(it->second.c_str(), &end);
    if (end == it->second.c_str() || !std::isfinite(value)) throw std::runtime_error("the plan duration is not a number");
    return value;
}

std::string replace_plan_field(const std::string & plan, const std::string & key, const std::string & value) {
    for (auto & f : plan_fields(plan)) {
        if (f.key != key) continue;
        size_t from = f.start + key.size() + 1;
        while (from < plan.size() && plan[from] == ' ') from++;
        size_t to = plan.find('\n', from);
        return plan.substr(0, from) + value + plan.substr(to);
    }
    size_t end = plan.find("</think>");
    return trim(plan.substr(0, end)) + "\n" + key + ": " + value + "\n" + plan.substr(end);
}

int music_budget(double seconds) {
    if (!std::isfinite(seconds) || seconds <= 0 || seconds > MAX_DURATION) throw std::runtime_error("duration must be within 600 seconds");
    int budget = (int) std::floor(seconds * MUSIC_RATE);
    if (budget < 2) throw std::runtime_error("duration is too short");
    return budget;
}

uint32_t next_codepoint(const std::string & s, size_t & i) {
    unsigned char c = (unsigned char) s[i];
    uint32_t      cp;
    int           extra;
    if (c < 0x80) cp = c, extra = 0;
    else if (c < 0xE0) cp = c & 0x1F, extra = 1;
    else if (c < 0xF0) cp = c & 0x0F, extra = 2;
    else cp = c & 0x07, extra = 3;
    i++;
    for (int k = 0; k < extra && i < s.size(); k++, i++) cp = (cp << 6) | ((unsigned char) s[i] & 0x3F);
    return cp;
}

// script based stand in for py3langid when the plan names no language
std::string guess_language(const std::string & words) {
    int ja = 0, ko = 0, zh = 0, ru = 0, th = 0, ar = 0, he = 0, el = 0, hi = 0, latin = 0;
    for (size_t i = 0; i < words.size();) {
        uint32_t cp = next_codepoint(words, i);
        if (cp >= 0x3040 && cp <= 0x30FF) ja++;
        else if (cp >= 0xAC00 && cp <= 0xD7AF) ko++;
        else if (cp >= 0x4E00 && cp <= 0x9FFF) zh++;
        else if (cp >= 0x0400 && cp <= 0x04FF) ru++;
        else if (cp >= 0x0E00 && cp <= 0x0E7F) th++;
        else if (cp >= 0x0600 && cp <= 0x06FF) ar++;
        else if (cp >= 0x0590 && cp <= 0x05FF) he++;
        else if (cp >= 0x0370 && cp <= 0x03FF) el++;
        else if (cp >= 0x0900 && cp <= 0x097F) hi++;
        else if (isalpha((int) (cp & 0x7F)) && cp < 0x80) latin++;
    }
    if (ja) return "ja";
    const std::pair<int, const char *> scripts[] = { { ko, "ko" }, { zh, "zh" }, { ru, "ru" }, { th, "th" }, { ar, "ar" }, { he, "he" }, { el, "el" }, { hi, "hi" } };
    int         best = latin;
    const char * code = "en";
    for (auto & s : scripts) {
        if (s.first > best) best = s.first, code = s.second;
    }
    return code;
}

std::string dit_language(const std::string & planned, const std::string & lyrics) {
    std::string words;
    bool        inside = false;
    for (char c : lyrics) {
        if (c == '[') inside = true;
        else if (c == ']') {
            inside = false;
            words += ' ';
        } else if (!inside) words += c;
    }
    words = trim(words);
    if (words.empty()) return "zxx";
    std::string first = trim(planned.substr(0, planned.find(',')));
    if (!first.empty() && first != "unknown" && first != "und" && first != "zxx" && first != "None" && first != "none" && first != "null" && first != "N/A") return first;
    return guess_language(words);
}

std::string meta_text(const std::string & v) {
    std::string t = trim(v);
    if (t.empty() || t == "-1" || t == "None" || t == "none" || t == "null" || t == "N/A") return "N/A";
    return t;
}

std::pair<std::string, std::string> format_condition(const std::string & caption, const std::string & lyrics, double duration,
                                                     const std::map<std::string, std::string> & meta, std::string * language) {
    auto get = [&](const char * k) {
        auto it = meta.find(k);
        return it == meta.end() ? std::string() : it->second;
    };
    std::string ts = meta_text(get("timesignature"));
    if (ts != "N/A") {
        size_t at = ts.find("time signature");
        if (at != std::string::npos) ts.erase(at, 14);
        ts = trim(ts);
        if (ts.empty()) ts = "N/A";
    }
    std::string metas = "- bpm: " + meta_text(get("bpm")) + "\n- timesignature: " + ts + "\n- keyscale: " + meta_text(get("keyscale")) +
                        "\n- duration: " + std::to_string((long long) std::ceil(duration)) + " seconds\n";
    std::string prompt = std::string("# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n") + caption +
                         "\n\n# Metas\n" + metas + "<|endoftext|>\n";
    *language          = dit_language(get("language"), lyrics);
    std::string lyric  = "# Languages\n" + *language + "\n\n# Lyric\n" + lyrics + "<|endoftext|>\n";
    return { prompt, lyric };
}

}  // namespace

std::map<std::string, StageSampling> default_sampling() {
    return {
        { "plan", { 1.0, 30, 0.9, 1.0, 0 } },
        { "abc", { 0.7, 30, 0.9, 1.005, 100 } },
        { "music", { 1.0, 100, 0.95, 1.2, 50 } },
    };
}

std::string completed_abc_prefix(const std::string & text) {
    size_t header_end = std::string::npos;
    for (size_t pos = 0; pos < text.size();) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) break;
        if (text.compare(pos, 2, "K:") == 0) {
            header_end = nl + 1;
            break;
        }
        pos = nl + 1;
    }
    if (header_end == std::string::npos) return "";
    std::string notation = text.substr(header_end);
    // blank out comments, field lines and quoted chord names, they can hold bar characters
    size_t line_start = 0;
    while (line_start < notation.size()) {
        size_t nl  = notation.find('\n', line_start);
        size_t end = nl == std::string::npos ? notation.size() : nl;
        size_t k   = line_start;
        while (k < end && (notation[k] == ' ' || notation[k] == '\t')) k++;
        bool field = k < end && (notation[k] == '%' || (k + 1 < end && isalpha((unsigned char) notation[k]) && notation[k + 1] == ':'));
        if (field) {
            std::fill(notation.begin() + line_start, notation.begin() + end, ' ');
        } else {
            for (size_t i = line_start; i < end; i++) {
                if (notation[i] == '"') {
                    size_t close = notation.find('"', i + 1);
                    if (close != std::string::npos && close < end) {
                        std::fill(notation.begin() + i, notation.begin() + close + 1, ' ');
                        i = close;
                    }
                } else if (notation[i] == '%') {
                    std::fill(notation.begin() + i, notation.begin() + end, ' ');
                    break;
                }
            }
        }
        line_start = end + 1;
    }
    size_t boundary = std::string::npos;
    for (size_t i = 0; i < notation.size();) {
        if (notation[i] == '|') {
            size_t e = i + 1;
            if (e < notation.size() && (notation[e] == '|' || notation[e] == ']' || notation[e] == ':')) e++;
            boundary = e;
            i        = e;
        } else if (notation[i] == ':' && i + 1 < notation.size() && notation[i + 1] == '|') {
            boundary = i + 2;
            i += 2;
        } else {
            i++;
        }
    }
    if (boundary == std::string::npos) return "";
    bool note = false;
    for (size_t i = 0; i < boundary && !note; i++) note = strchr("ABCDEFGabcdefgzZ", notation[i]) && notation[i];
    if (!note) return "";
    return text.substr(0, header_end + boundary);
}

std::map<std::string, std::string> score_metas(const std::string & abc) {
    std::map<std::string, std::string> out;
    for (const std::string & raw : split_lines(abc)) {
        std::string line = trim(raw);
        if (starts_with(line, "K:")) {
            std::string v = trim(line.substr(2));
            if (v.empty() || v[0] < 'A' || v[0] > 'G') continue;
            std::string note(1, v[0]);
            size_t      i = 1;
            if (i < v.size() && (v[i] == '#' || v[i] == 'b')) note += v[i] == 'b' ? "\xE2\x99\xAD" : "#", i++;
            std::string mode = trim(v.substr(i));
            bool        minor = mode == "m" || mode == "min" || mode == "minor";
            if (!(mode.empty() || minor || mode == "maj" || mode == "major")) continue;
            out["keyscale"] = note + (minor ? " minor" : " major");
        } else if (starts_with(line, "M:")) {
            std::string v = trim(line.substr(2));
            size_t      slash = v.find('/');
            if (slash != std::string::npos && slash > 0 && std::all_of(v.begin(), v.begin() + slash, ::isdigit)) out["timesignature"] = v.substr(0, slash);
        } else if (starts_with(line, "Q:")) {
            int    num = 0, den = 0;
            double value = 0;
            if (sscanf(line.c_str() + 2, " %d/%d = %lf", &num, &den, &value) == 3 && den > 0) {
                double bpm  = value * 4 * num / den;
                out["bpm"]  = bpm == std::floor(bpm) ? std::to_string((long long) bpm) : g15(std::round(bpm * 10) / 10);
            }
        }
    }
    return out;
}

void Turns::take() {
    std::unique_lock<std::mutex> lock(mu_);
    const uint64_t               ticket = next_++;
    cv_.wait(lock, [&] { return serving_ == ticket; });
}

void Turns::give() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        serving_++;
    }
    cv_.notify_all();
}

namespace {

struct Turn {
    Turns & turns;
    explicit Turn(Turns & t) : turns(t) { turns.take(); }
    ~Turn() { turns.give(); }
};

}  // namespace

Engine::Engine(Lm & lm, Audio & audio) : lm_(lm), audio_(audio) {
    first_ = lm_.token_id("<|00000|>");
    last_  = lm_.token_id("<|32767|>");
    if (first_ < 0 || last_ - first_ + 1 != MUSIC_VOCAB) throw std::runtime_error("the tokenizer has no contiguous music token range");
    think_ = lm_.token_id("</think>");
    eos_   = lm_.token_id("<|endoftext|>");
    int end = lm_.token_id("<|im_end|>");
    if (think_ < 0 || eos_ < 0) throw std::runtime_error("the tokenizer is missing </think> or <|endoftext|>");
    stops_ = { eos_ };
    if (end >= 0 && end != eos_) stops_.push_back(end);
    std::sort(stops_.begin(), stops_.end());
}

SongResult Engine::run(const SongRequest & req, const SongCallbacks & cb) {
    auto cancelled = [&] { return cb.cancelled && cb.cancelled(); };
    auto progress  = [&](const char * stage, int done, int total) {
        if (cb.progress) cb.progress(stage, done, total);
    };
    auto enc = [&](const std::string & s) { return lm_.tokenize(s); };
    auto dec = [&](const std::vector<int> & ids) { return lm_.detokenize(ids); };
    auto cat = [](std::vector<int> a, const std::vector<int> & b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };

    auto sampling = default_sampling();
    for (auto & [k, v] : req.sampling) sampling[k] = v;

    SongResult  result;
    const auto  began = std::chrono::steady_clock::now();
    std::string user = prepare_user_prompt(req.caption, req.lyrics);
    const std::string prior = build_prior_turn(req);
    bool        use_abc = req.abc || !req.score.empty() || !req.score_start.empty();
    double      maximum = req.max_duration ? std::min(*req.max_duration, MAX_DURATION) : MAX_DURATION;
    std::optional<double> duration_req;
    if (req.duration) duration_req = std::min(*req.duration, maximum);
    // a reference made of music tokens is cut so it, the score and the song still fit the window
    std::string reference = req.reference;
    if (!reference.empty() && reference.size() % 9 == 0 && reference.compare(0, 2, "<|") == 0) {
        const int frames = (int) reference.size() / 9;
        const int score  = req.score.empty() ? (use_abc ? frames : 0) : (int) enc(req.score).size();
        const int fixed  = (int) enc(build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: true", prior)).size() + score + 768;
        const int room   = lm_.context() - fixed;
        const int fit    = duration_req ? room - (int) std::lround(*duration_req * MUSIC_RATE) : room / 2;
        fprintf(stderr, "[flash] reference %d frames, score %d tokens, prompt and plan %d, room for %d\n", frames, score, fixed - score, std::max(fit, 0));
        if (fit < 250) {
            reference.clear();
            result.warnings.push_back("the reference was left out, the score and the song fill the model's window on their own");
        } else if (fit < frames) {
            reference.resize((size_t) fit * 9);
            result.warnings.push_back("the reference was cut to its first " + std::to_string(fit / MUSIC_RATE) + " seconds so the song still fits");
        }
    }
    const std::string slot = "\n\n# Reference\n" + (reference.empty() ? std::string("none") : reference) + "\nuse_abc: ";
    std::string chat = build_chat_prompt(user + slot + (use_abc ? "true" : "false"), prior);
    int         music_limit = music_budget(duration_req ? *duration_req : maximum);
    if (!prior.empty()) {
        // the new score is about as long as the source's, the music gets what is left
        const int score = (int) enc(req.score.empty() ? longest_prior_score(req) : req.score).size();
        const int room  = lm_.context() - (int) enc(chat).size() - score - 512;
        fprintf(stderr, "[flash] remix prompt %d tokens, room for %d music frames\n", (int) enc(chat).size(), room);
        if (room < 250) throw std::runtime_error("the source song's score and lyrics fill the model's window, try a shorter song");
        if (room < music_limit) {
            if (duration_req) result.warnings.push_back("the song was capped at " + std::to_string(room / MUSIC_RATE) + " seconds so it fits beside the source");
            music_limit = room;
        }
    }

    std::map<std::string, std::string> given;
    auto number_text = [](double v) { return v == std::floor(v) ? std::to_string((long long) v) : g15(v); };
    if (req.bpm) given["bpm"] = number_text(*req.bpm);
    if (!trim(req.keyscale).empty()) given["keyscale"] = trim(req.keyscale);
    if (!trim(req.timesignature).empty()) given["timesignature"] = trim(req.timesignature);
    if (duration_req) given["duration"] = g15(*duration_req);
    if (req.keep_caption) given["caption"] = yaml_caption(req.caption);
    int caption_forced = 0;

    // the negative lane sees the same song without the style, guidance pushes away from it
    const int   spare  = lm_.guide_lanes();
    const bool  guided = req.guidance != 1.0 && spare > 0;
    if (req.guidance != 1.0 && !guided) result.warnings.push_back("this server has no second lane for guidance, it was left off");
    // a second negative lane that never hears the reference, its scale is how hard the song leans on it
    const bool  heard = req.reference_guidance != 1.0 && !reference.empty() && spare > (guided ? 1 : 0);
    if (req.reference_guidance != 1.0 && !reference.empty() && !heard) result.warnings.push_back("this server has no lane left for the reference weight, it was left off");
    const bool  remixed = req.prior_guidance != 1.0 && !prior.empty() && spare > (guided ? 1 : 0) + (heard ? 1 : 0);
    if (req.prior_guidance != 1.0 && !prior.empty() && !remixed) result.warnings.push_back("this server has no lane left for the score weight, it was left off");
    const std::string abc_flag = slot + (use_abc ? "true" : "false");
    const std::string deaf_slot = "\n\n# Reference\nnone\nuse_abc: ";
    // with the reference's own lyrics in this lane the weight stops pulling the old words back in over edited ones
    const std::string user_deaf = trim(req.reference_lyrics).empty() || req.reference_guidance <= 1.0 ? user : prepare_user_prompt(req.caption, req.reference_lyrics);
    const std::string chat_deaf = build_chat_prompt(user_deaf + deaf_slot + (use_abc ? "true" : "false"), prior);
    std::string null_user = "NO USER INPUT";
    const std::string exclude = utf8_prefix(trim(req.guidance_exclude), 1000);
    if (req.guidance_null == "input_ref") null_user += abc_flag;
    else if (req.guidance_null == "caption") {
        const size_t at = user.find("\n\n# Lyric\n");
        null_user       = (exclude.empty() ? std::string() : "# Caption\n" + exclude + "\n\n") + (at == std::string::npos ? std::string("# Lyric\n[Instrumental]\n") : user.substr(at + 2)) + abc_flag;
    }
    const std::string chat_null = build_chat_prompt(null_user, prior);
    const std::string chat_blind = build_chat_prompt(user + abc_flag);
    auto keeps = [&](const char * what) { return req.guidance_keep.find(what) != std::string::npos; };
    // keep is a list: plan (whole plan), meta (plan without its caption), score
    auto null_side = [&](const std::string & plan_text, const std::string & score_block) {
        std::string kept = "<think>\n</think>";
        if (keeps("plan")) kept = plan_text;
        else if (keeps("meta")) {
            kept        = plan_text;
            auto fields = plan_fields(kept);
            for (size_t i = 0; i < fields.size(); i++) {
                if (fields[i].key != "caption") continue;
                const size_t end = i + 1 < fields.size() ? fields[i + 1].start : kept.find("</think>");
                kept.replace(fields[i].start, end - fields[i].start, exclude.empty() ? std::string() : "caption: " + exclude + "\n");
                break;
            }
        }
        return chat_null + kept + (keeps("score") ? score_block : std::string());
    };
    auto guides = [&](const std::string & name) { return guided && req.guidance_stages.find(name) != std::string::npos; };

    std::string stage = "plan";
    std::vector<int> prefix = enc(chat), ids;
    std::vector<int> negative = enc(chat_null);
    std::vector<int> deaf = enc(chat_deaf);
    std::vector<int> blind = enc(chat_blind);
    const std::vector<int> chat_ids = prefix, null_ids = negative, deaf_ids = deaf, blind_ids = blind;
    // everything before the plan is the same for every song of a batch and for a retry
    auto opening = [](const std::vector<int> & chat, const std::vector<int> & now) {
        size_t n = 0;
        while (n < chat.size() && n < now.size() && chat[n] == now[n]) n++;
        return n ? n - 1 : n;
    };
    std::vector<int> music;
    std::string plan, score;
    if (req.plan.find("</think>") != std::string::npos) ids = enc(req.plan);
    std::map<std::string, std::string> meta;
    double      duration = 0;
    int         attempt  = 0;

    std::vector<int> prompt_ids, lyric_ids;
    std::vector<float> latent;  // accepted latent rows
    int64_t           committed = 0;
    std::vector<float> pending;
    int               windows = 0;
    std::vector<float> pcm_out;
    std::atomic<int64_t> published{ 0 };
    std::atomic<bool>    lm_done{ false };
    auto render_progress = [&] {
        const int total = (int) music.size();
        progress("render", (int) std::min<int64_t>(total, published.load() / SAMPLES_PER_FRAME), total);
    };

    auto publish = [&](const float * data, size_t frames) {
        pcm_out.insert(pcm_out.end(), data, data + frames * 2);
        published += (int64_t) frames;
        if (cb.audio && frames) cb.audio(data, frames);
        // once the lm is done the job is only waiting on this, so it reports frames played out of the song
        if (lm_done.load()) render_progress();
    };

    // every window gets the render reference as locked frames in front, they come off again before the decoder
    auto denoise = [&](DitJob & job) {
        const auto & tokens = req.render_reference_tokens;
        if (tokens.empty()) return audio_.denoise(job);
        job.music_tokens.insert(job.music_tokens.begin(), tokens.begin(), tokens.end());
        job.reference.insert(job.reference.begin(), req.render_reference_latent.begin(), req.render_reference_latent.end());
        std::vector<float> rows = audio_.denoise(job);
        rows.erase(rows.begin(), rows.begin() + tokens.size() * LATENT_DIM);
        return rows;
    };

    // streaming windows render on their own thread while the lm keeps writing, like the reference workers
    std::mutex              stream_mu;
    std::condition_variable stream_cv;
    bool                    stream_closed = false;
    bool                    stream_abort  = false;
    std::atomic<bool>       render_failed{ false };
    std::exception_ptr      render_error;
    std::thread             renderer;

    // the first window covers 256 frames, then 512 new frames over a 256 frame overlap
    auto render_loop = [&] {
        for (;;) {
            const int        previous = (int) (latent.size() / LATENT_DIM);
            const int        overlap  = std::min(previous, WIN_CONTEXT);
            const int        target   = previous ? previous + WIN_HOP : WIN_CONTEXT;
            const int        start    = previous - overlap;
            int              end      = 0;
            bool             final    = false;
            std::vector<int> slice;
            {
                std::unique_lock<std::mutex> lock(stream_mu);
                for (;;) {
                    if (stream_abort || cancelled()) return;
                    const int available = (int) music.size();
                    if (stream_closed && available <= previous) return;
                    if (available > previous && (stream_closed || available >= target)) break;
                    stream_cv.wait_for(lock, std::chrono::milliseconds(100));
                }
                const int available = (int) music.size();
                end   = std::min(available, target);
                final = stream_closed && end == available;
                slice.assign(music.begin() + start, music.begin() + end);
            }
            const int  redo = std::min(overlap, req.redo);
            DitJob     job;
            job.lora         = req.dit_lora;
            job.vocal_tokens = req.vocal_tokens;
            job.vocal_scale  = req.vocal_scale;
            job.music_tokens = slice;
            job.prompt_ids   = prompt_ids;
            job.lyric_ids    = lyric_ids;
            job.reference.assign(latent.begin() + (size_t) start * LATENT_DIM, latent.begin() + (size_t) (start + overlap) * LATENT_DIM);
            job.seed    = req.seed;
            job.redo    = redo;
            job.steps   = req.steps;
            job.sampler = req.sampler;
            const size_t rows = req.init_latent.size() / LATENT_DIM;
            // a window running past the end of the recording starts from noise, silence rows would drag it quiet
            if (req.init_noise < 1.0f && (size_t) end <= rows) {
                job.init.assign(req.init_latent.begin() + (size_t) start * LATENT_DIM, req.init_latent.begin() + (size_t) end * LATENT_DIM);
                job.init_noise = req.init_noise;
            }
            std::vector<float> window_latent, pcm;
            const int          length = end - start;
            {
                // a whole window per turn, so each song hears new audio before the next one renders
                Turn turn(turns_);
                window_latent = denoise(job);
                if (cancelled()) return;
                pcm = audio_.decode(window_latent, length, committed - (int64_t) start * SAMPLES_PER_FRAME, false);
            }
            windows++;
            // blend the held tail of the last window into this one, publish what is stable
            const size_t frames = pcm.size() / 2;
            const size_t fade   = std::min(pending.size() / 2, frames);
            for (size_t i = 0; i < fade; i++) {
                const float w = fade > 1 ? (float) i / (float) (fade - 1) : 0.0f;
                for (int c = 0; c < 2; c++) pcm[i * 2 + c] = (1 - w) * pending[i * 2 + c] + w * pcm[i * 2 + c];
            }
            const int64_t stable = (int64_t) (final ? end : std::max(0, end - WIN_CONTEXT)) * SAMPLES_PER_FRAME;
            const size_t  count  = (size_t) std::min<int64_t>((int64_t) frames, std::max<int64_t>(0, stable - committed));
            publish(pcm.data(), count);
            committed += (int64_t) count;
            pending.assign(pcm.begin() + count * 2, pcm.end());
            latent.resize((size_t) start * LATENT_DIM);
            latent.insert(latent.end(), window_latent.begin(), window_latent.end());
        }
    };

    // the other renderer's codec reads each token one frame later, so it gets them one behind with the first doubled
    int  handed = 0;
    auto pull   = [&](std::vector<int> & more) {
        std::unique_lock<std::mutex> lock(stream_mu);
        for (;;) {
            if (stream_abort || cancelled()) return false;
            const int available = (int) music.size();
            if (available > handed) {
                for (int j = handed; j < available; j++) more.push_back(music[std::max(0, j - 1)]);
                handed = available;
                return true;
            }
            if (stream_closed) return false;
            stream_cv.wait_for(lock, std::chrono::milliseconds(100));
        }
    };

    auto start_renderer = [&] {
        renderer = std::thread([&] {
            try {
                if (cb.outside) cb.outside(score, pull, publish);
                else render_loop();
            } catch (...) {
                std::lock_guard<std::mutex> lock(stream_mu);
                render_error = std::current_exception();
                render_failed = true;
            }
        });
    };
    auto stop_renderer = [&](bool abort) {
        if (!renderer.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(stream_mu);
            stream_closed = true;
            stream_abort  = abort;
        }
        stream_cv.notify_all();
        renderer.join();
    };
    struct Joiner {
        std::function<void()> f;
        ~Joiner() { f(); }
    } joiner{ [&] { stop_renderer(true); } };

    auto render_whole = [&] {
        progress("render", 0, 1);
        DitJob job;
        job.lora         = req.dit_lora;
        job.vocal_tokens = req.vocal_tokens;
        job.vocal_scale  = req.vocal_scale;
        job.music_tokens = music;
        job.prompt_ids   = prompt_ids;
        job.lyric_ids    = lyric_ids;
        job.seed         = req.seed;
        job.redo         = 0;
        job.steps        = req.steps;
        job.sampler      = req.sampler;
        job.full_context = true;
        job.init         = req.init_latent;
        job.init_noise   = req.init_noise;
        Turn turn(turns_);
        latent = denoise(job);
        if (cancelled()) throw Cancelled();
        progress("decode", 0, 1);
        std::vector<float> pcm = audio_.decode(latent, (int) music.size(), 0, false);
        publish(pcm.data(), pcm.size() / 2);
    };

    // a repaint renders only the gap with 10 s of the real song held on each side, the caller splices it back in
    auto render_repaint = [&](int kept) {
        progress("render", 0, 1);
        const int after = (int) std::min(req.suffix_tokens.size(), req.suffix_latent.size() / LATENT_DIM);
        const int ahead = std::min(after, WIN_CONTEXT), from = std::max(0, kept - WIN_CONTEXT);
        DitJob job;
        job.lora         = req.dit_lora;
        job.vocal_tokens = req.vocal_tokens;
        job.vocal_scale  = req.vocal_scale;
        job.music_tokens.assign(music.begin() + from, music.end());
        job.music_tokens.insert(job.music_tokens.end(), req.suffix_tokens.begin(), req.suffix_tokens.begin() + ahead);
        job.prompt_ids   = prompt_ids;
        job.lyric_ids    = lyric_ids;
        job.reference.assign(latent.begin() + (size_t) from * LATENT_DIM, latent.begin() + (size_t) kept * LATENT_DIM);
        job.tail.assign(req.suffix_latent.begin(), req.suffix_latent.begin() + (size_t) ahead * LATENT_DIM);
        job.seed         = req.seed;
        job.redo         = req.redo;
        job.steps        = req.steps;
        job.sampler      = req.sampler;
        job.full_context = true;
        Turn turn(turns_);
        latent           = audio_.denoise(job);
        if (cancelled()) throw Cancelled();
        progress("decode", 0, 1);
        std::vector<float> pcm = audio_.decode(latent, (int) job.music_tokens.size(), 0, false);
        publish(pcm.data(), pcm.size() / 2);
        result.audio_offset = (double) from / FRAME_RATE;
        music.insert(music.end(), req.suffix_tokens.begin(), req.suffix_tokens.end());
    };

    std::string style_from;
    // sample one stage from prefix + ids, mirrors backend/cpp/lm.py
    auto sample = [&](uint64_t seed, int limit, std::string & reason, int & stop_id) {
        const std::string marker = stage == "plan" ? "</think>" : stage == "abc" ? "</abc>" : "";
        std::string       written;
        if (!ids.empty() && stage != "music") {
            written = dec(ids);
            if (written.find(marker) != std::string::npos) {
                reason  = "stop";
                stop_id = stage == "plan" ? think_ : -2;
                return;
            }
        }
        std::vector<int> full = cat(prefix, ids);
        int remaining = std::min(limit - (int) ids.size(), CONTEXT_TOKENS - (int) full.size());
        if (remaining <= 0) {
            reason = "length";
            return;
        }
        const StageSampling & s = sampling[stage];
        Recipe                r;
        r.seed        = seed;
        r.limit       = remaining;
        r.temperature = s.temperature;
        r.top_k       = s.top_k;
        r.top_p       = s.top_p;
        r.penalty     = s.penalty;
        r.window      = s.window;
        r.history     = (int) ids.size();
        if (stage == "music") {
            r.allow_first = first_;
            r.allow_last  = last_;
        } else {
            r.block_first = stage == "plan" ? first_ : eos_;
            r.block_last  = last_;
        }
        r.draft = stage == "music" ? req.draft_music : req.draft_text;
        r.guide_within = req.guidance_within;
        r.opening      = opening(chat_ids, prefix);
        std::vector<Lane> lanes;
        double            live_style = req.guidance, live_heard = req.reference_guidance;
        // in the plan only the caption is guided, tempo, key and length stay the model's own call
        auto in_caption = [&] {
            auto fields = plan_fields(written);
            return !fields.empty() && fields.back().key == "caption";
        };
        // strong weights can wreck the caption text, so the plan caps the reference and every retry eases both toward plain
        const double ease = std::max(0.0, 1.0 - attempt / 3.0);
        // the caption is the style, so the reference only pushes it at the top of the range
        const double heard_caption = req.reference_guidance <= 2.0 ? std::min(req.reference_guidance, 1.0) : req.reference_guidance - 1.0;
        auto plan_scales = [&] {
            const bool on = in_caption();
            live_style    = on ? 1.0 + (req.guidance - 1.0) * ease : 1.0;
            live_heard    = on ? 1.0 + (heard_caption - 1.0) * ease : 1.0;
        };
        // the score header is plain syntax, stacked weights garble it, so the score is only guided after the K: line
        double live_prior = req.prior_guidance;
        auto abc_scales = [&] {
            const std::string text = req.score_start + written;
            const size_t      k    = text.compare(0, 2, "K:") == 0 ? 0 : text.find("\nK:");
            const bool        on   = k != std::string::npos && text.find('\n', k + 1) != std::string::npos;
            live_style = on ? req.guidance : 1.0;
            live_heard = on ? req.reference_guidance : 1.0;
            live_prior = on ? req.prior_guidance : 1.0;
        };
        const bool plan_live = stage == "plan";
        const bool abc_live  = stage == "abc";
        if (plan_live) plan_scales();
        if (abc_live) abc_scales();
        const bool live = plan_live || abc_live;
        if (guides(stage)) lanes.push_back({ cat(negative, ids), req.guidance, live ? &live_style : nullptr, opening(null_ids, negative) });
        if (heard && req.reference_stages.find(stage) != std::string::npos) lanes.push_back({ cat(deaf, ids), req.reference_guidance, live ? &live_heard : nullptr, opening(deaf_ids, deaf) });
        if (remixed && req.prior_stages.find(stage) != std::string::npos) lanes.push_back({ cat(blind, ids), req.prior_guidance, abc_live ? &live_prior : nullptr, opening(blind_ids, blind) });
        if (!lanes.empty() && !req.draft_guided) r.draft = 0;
        r.stops = stops_;
        if (stage == "plan") r.stops.push_back(think_);
        bool finished = false;
        int  produced = 0;
        auto on_token = [&](int token, const std::string & piece) {
            ids.push_back(token);
            produced++;
            if (produced == 1) {
                const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                fprintf(stderr, "[flash] %s first token %.1f s in, %zu prompt tokens, %zu extra lanes\n", stage.c_str(), waited, full.size(), lanes.size());
            }
            if (stage == "music") {
                {
                    std::lock_guard<std::mutex> lock(stream_mu);
                    music.push_back(token - first_);
                }
                if (produced % 25 == 0) {
                    // the plan's length, not the 600 s budget, so progress reads right on auto duration
                    const int planned = duration > 0 ? std::min(music_limit, (int) std::lround(duration * FRAME_RATE)) : music_limit;
                    progress("music", (int) music.size(), std::max(planned, (int) music.size()));
                }
                if (req.stream && req.overlap && !prompt_ids.empty()) {
                    if (!renderer.joinable()) start_renderer();
                    stream_cv.notify_one();
                }
                return !render_failed.load();
            }
            written += piece;
            if (plan_live) plan_scales();
            if (abc_live) abc_scales();
            if (produced % 8 == 0) progress(stage.c_str(), produced, 0);
            size_t at = written.find(marker);
            if (at != std::string::npos) {
                finished = true;
                return false;
            }
            // a kept caption replaces whatever comes next, so stop once the tempo is down
            if (plan_live && given.count("caption") && !given.count("bpm")) {
                auto fields = plan_fields(written);
                if (fields.size() == 1 && fields[0].key == "bpm") {
                    const size_t end = written.find('\n', fields[0].start);
                    if (end != std::string::npos) {
                        style_from = written.substr(0, end + 1);
                        return false;
                    }
                }
            }
            return true;
        };
        ReferenceHide hide;
        hide.first = first_;
        hide.last  = last_;
        if (stage == "music") {
            hide.frames   = (int) std::lround(req.reference_hide * FRAME_RATE);
            hide.expected = duration > 0 ? std::min(music_limit, (int) std::lround(duration * FRAME_RATE)) : music_limit;
        }
        lm_.hide_reference(hide, req.slot);
        SampleResult res = lm_.sample(r, full, on_token, cancelled, lanes, req.slot);
        if (hide.frames > 0) fprintf(stderr, "[flash] %d music frames written with %lld reference cells hidden\n", (int) ids.size(), lm_.hidden_cells());
        if (res.end == SampleEnd::Paused) throw Cancelled();
        if (finished || (stage == "plan" && res.end == SampleEnd::Stop && res.stop_id == think_)) {
            reason  = "stop";
            stop_id = stage == "plan" ? think_ : -2;
            return;
        }
        if (res.end == SampleEnd::Stop) {
            reason  = "stop";
            stop_id = res.stop_id;
            return;
        }
        reason = "length";
    };

    std::vector<float> kept_latent = req.prefix_latent;
    if (kept_latent.empty() && !req.prefix_yue.empty()) {
        if (!audio_.has_translator()) throw std::runtime_error("continuing from a song needs the latent translator, put translator.gguf next to the other flash models");
        kept_latent = audio_.translate(req.prefix_yue);
    }
    const int kept = (int) std::min(req.prefix_tokens.size(), kept_latent.size() / LATENT_DIM);
    for (;;) {
        if (cancelled()) throw Cancelled();
        if (stage == "music" && ids.empty() && kept > 0) {
            std::lock_guard<std::mutex> lock(stream_mu);
            if (music.empty()) {
                for (int i = 0; i < kept; i++) ids.push_back(req.prefix_tokens[i] + first_);
                music.assign(req.prefix_tokens.begin(), req.prefix_tokens.begin() + kept);
                latent.assign(kept_latent.begin(), kept_latent.begin() + (size_t) kept * LATENT_DIM);
                // one second of the kept part is decoded too, so the join can be crossfaded
                committed = (int64_t) std::max(0, kept - 25) * SAMPLES_PER_FRAME;
            }
        }
        if (stage == "plan" && ids.empty() && given.count("bpm")) ids = enc("<think>\nbpm: " + given["bpm"] + "\n" + (given.count("caption") ? caption_lock(given) : ""));
        progress(stage.c_str(), 0, 0);
        const int      limit = stage == "plan" ? 1024 : stage == "abc" ? 8192 : music_limit;
        const uint64_t seed  = stage == "plan" ? req.seed + (uint64_t) attempt * RETRY_STRIDE : req.seed + (stage == "music" ? 1 : 0);
        std::string    reason;
        int            stop_id = -1;
        sample(seed, limit, reason, stop_id);
        if (!style_from.empty()) {
            ids = enc(style_from + caption_lock(given));
            style_from.clear();
            continue;
        }
        if (stage == "plan") {
            if (stop_id == think_ && (ids.empty() || ids.back() != think_)) ids.push_back(think_);
            try {
                std::string text = dec(ids);
                size_t      at   = text.find("</think>");
                if (at == std::string::npos) throw std::runtime_error("the language model did not close the plan");
                plan = text.substr(0, at + 8);
                if (auto forced = given_plan_prefix(plan, given)) {
                    // a kept caption that never reads back the same would loop here, so it gets let go
                    if (given.count("caption") && ++caption_forced > 8) {
                        given.erase("caption");
                    } else {
                        ids = enc(*forced);
                        continue;
                    }
                    if (auto rest = given_plan_prefix(plan, given)) {
                        ids = enc(*rest);
                        continue;
                    }
                }
                meta = parse_plan(plan);
                double planned = plan_duration(meta);
                duration       = given.count("duration") ? planned : std::max(MIN_AUTO_DURATION, std::min(planned, MAX_DURATION));
            } catch (const std::runtime_error & e) {
                attempt++;
                std::string bad = dec(ids).substr(0, 500);
                std::replace(bad.begin(), bad.end(), '\n', '|');
                fprintf(stderr, "[flash] plan try %d failed: %s, it wrote: %s\n", attempt, e.what(), bad.c_str());
                if (attempt >= 5) throw std::runtime_error(std::string("the plan failed five times: ") + e.what());
                ids.clear();
                continue;
            }
            duration = std::min(duration, maximum);
            if (duration != plan_duration(meta)) {
                plan = replace_plan_field(plan, "duration", g15(duration));
                meta = parse_plan(plan);
            }
            result.plan_attempts = attempt + 1;
            std::string caption  = req.keep_caption ? one_line(req.caption) : meta.count("caption") ? meta["caption"] : trim(req.caption);
            auto        texts    = format_condition(caption, trim(req.lyrics), duration, meta, &result.language);
            prompt_ids           = enc(texts.first);
            lyric_ids            = enc(texts.second);
            if (prompt_ids.size() > 512) prompt_ids.resize(512);
            if (lyric_ids.size() > 2048) lyric_ids.resize(2048);
            result.caption_used = caption;
            if (cb.planned) cb.planned(plan, meta);
            if (req.plan_only) {
                result.plan             = plan;
                result.metadata         = meta;
                result.duration_seconds = duration;
                return result;
            }
            if (!req.tokens.empty()) {
                std::lock_guard<std::mutex> lock(stream_mu);
                music.assign(req.tokens.begin(), req.tokens.begin() + std::min(req.tokens.size(), (size_t) music_limit));
                break;
            }
            if (!req.score.empty()) {
                score  = req.score + "\n";
                if (cb.scored) cb.scored(req.score);
                stage    = "music";
                prefix   = enc(chat + plan + "\n<abc>\n" + req.score + "\n</abc>" + "\n\n");
                negative = enc(null_side(plan, "\n<abc>\n" + req.score + "\n</abc>") + "\n\n");
                deaf     = enc(chat_deaf + plan + "\n<abc>\n" + req.score + "\n</abc>" + "\n\n");
                blind    = enc(chat_blind + plan + "\n<abc>\n" + req.score + "\n</abc>" + "\n\n");
                ids.clear();
                continue;
            }
            const std::string opening = use_abc ? "\n<abc>\n" + req.score_start : "\n\n";
            stage    = use_abc ? "abc" : "music";
            prefix   = enc(chat + plan + opening);
            negative = enc(null_side(plan, "") + opening);
            deaf     = enc(chat_deaf + plan + opening);
            blind    = enc(chat_blind + plan + opening);
            ids.clear();
        } else if (stage == "abc") {
            std::string text = req.score_start + dec(ids);
            size_t      at   = text.find("</abc>");
            if (reason == "stop" && stop_id == -2 && at != std::string::npos && !ends_with(text, "</abc>")) {
                text = text.substr(0, at + 6);
                ids  = enc(text);
            }
            if (!(reason == "stop" && stop_id == -2) || !ends_with(text, "</abc>")) {
                std::string complete = completed_abc_prefix(text);
                if (complete.empty()) {
                    if (!req.music) throw std::runtime_error("the score has no complete bar, try again");
                    result.warnings.push_back("the score has no complete bar, the music was written without it");
                    std::string without = build_chat_prompt(user + slot + "false", prior);
                    stage    = "music";
                    prefix   = enc(without + plan + "\n\n");
                    negative = enc(null_side(plan, "") + "\n\n");
                    deaf     = enc(build_chat_prompt(user_deaf + deaf_slot + "false", prior) + plan + "\n\n");
                    blind    = enc(build_chat_prompt(user + slot + "false") + plan + "\n\n");
                    ids.clear();
                    continue;
                }
                result.warnings.push_back("the score was not closed, complete bars were kept");
                text = complete + "\n</abc>";
            }
            score = text.substr(0, text.size() - 6);
            if (cb.scored) cb.scored(score);
            if (!req.music) break;
            stage    = "music";
            prefix   = enc(chat + plan + "\n<abc>\n" + text + "\n\n");
            negative = enc(null_side(plan, "\n<abc>\n" + text) + "\n\n");
            deaf     = enc(chat_deaf + plan + "\n<abc>\n" + text + "\n\n");
            blind    = enc(chat_blind + plan + "\n<abc>\n" + text + "\n\n");
            ids.clear();
        } else {
            if (music.empty()) throw std::runtime_error("the language model wrote no music tokens");
            break;
        }
    }
    if (cb.lm_finished) cb.lm_finished();
    if (!req.music) {
        if (score.empty()) throw std::runtime_error("the language model wrote no playable score");
        result.plan             = plan;
        result.abc              = score;
        result.metadata         = meta;
        result.duration_seconds = duration;
        return result;
    }
    progress("music", (int) music.size(), (int) music.size());
    if (!req.render) {
        result.plan             = plan;
        result.abc              = score;
        result.metadata         = meta;
        result.duration_seconds = duration;
        result.music_tokens     = music;
        return result;
    }

    if (!req.suffix_tokens.empty()) {
        render_repaint(kept);
    } else if (req.stream || cb.outside) {
        lm_done = true;
        render_progress();
        if (!renderer.joinable()) start_renderer();
        stop_renderer(false);
        if (render_error) std::rethrow_exception(render_error);
        if (cancelled()) throw Cancelled();
        if (!pending.empty()) {
            publish(pending.data(), pending.size() / 2);
            pending.clear();
        }
    } else {
        render_whole();
    }
    result.plan             = plan;
    result.abc              = score;
    result.metadata         = meta;
    result.duration_seconds = duration;
    result.music_tokens     = music;
    result.latent           = latent;
    result.pcm              = std::move(pcm_out);
    return result;
}

SongResult Engine::render_feed(const SongRequest & req, const SongCallbacks & cb) {
    auto cancelled = [&] { return cb.cancelled && cb.cancelled(); };
    auto progress  = [&](const char * stage, int done, int total) {
        if (cb.progress) cb.progress(stage, done, total);
    };
    if (!req.feed) throw std::runtime_error("render_feed needs a token feed");
    const size_t close = req.plan.find("</think>");
    if (close == std::string::npos) throw std::runtime_error("plan must be the finished plan of the song the tokens come from");
    SongResult result;
    result.plan             = req.plan.substr(0, close + 8);
    result.metadata         = parse_plan(result.plan);
    result.duration_seconds = plan_duration(result.metadata);
    const std::string caption = req.keep_caption ? one_line(req.caption) : result.metadata.count("caption") ? result.metadata["caption"] : trim(req.caption);
    auto              texts   = format_condition(caption, trim(req.lyrics), result.duration_seconds, result.metadata, &result.language);
    std::vector<int>  prompt_ids = lm_.tokenize(texts.first), lyric_ids = lm_.tokenize(texts.second);
    if (prompt_ids.size() > 512) prompt_ids.resize(512);
    if (lyric_ids.size() > 2048) lyric_ids.resize(2048);
    result.caption_used = caption;

    // the next window redoes the last redo frames and the decoder needs about 16 frames of edge, so less hold would click
    const int first = std::clamp(req.stream_first, 25, WIN_CONTEXT + WIN_HOP);
    const int hop   = std::clamp(req.stream_hop, 25, WIN_HOP);
    const int hold  = std::clamp(req.stream_hold, req.redo + 16, WIN_CONTEXT);
    const int limit = (int) (MAX_DURATION * MUSIC_RATE);

    std::vector<int> music;
    bool             ended = false;
    auto want = [&](int target) {
        while (!ended && (int) music.size() < target) {
            if (cancelled()) throw Cancelled();
            std::vector<int> more;
            if (!req.feed(more)) ended = true;
            for (int t : more) {
                if ((int) music.size() >= limit) break;
                music.push_back(std::clamp(t, 0, MUSIC_VOCAB - 1));
            }
            if ((int) music.size() >= limit) ended = true;
        }
    };

    const auto         began = std::chrono::steady_clock::now();
    auto               since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count(); };
    std::vector<float> latent, pending, pcm_out;
    int64_t            committed   = 0;
    int                windows     = 0;
    double             first_audio = -1, waited = 0, worked = 0;
    auto publish = [&](const float * data, size_t frames) {
        if (!frames) return;
        if (first_audio < 0) first_audio = since();
        pcm_out.insert(pcm_out.end(), data, data + frames * 2);
        if (cb.audio) cb.audio(data, frames);
    };
    progress("render", 0, 0);
    for (;;) {
        const int previous = (int) (latent.size() / LATENT_DIM);
        const int overlap  = std::min(previous, WIN_CONTEXT);
        const int target   = previous ? previous + hop : first;
        const double asked = since();
        want(target);
        waited += since() - asked;
        const int available = (int) music.size();
        if (available <= previous) break;
        const int  end   = std::min(available, target);
        const bool final = ended && end == available;
        const int  start = previous - overlap;
        DitJob     job;
        job.lora         = req.dit_lora;
        job.vocal_tokens = req.vocal_tokens;
        job.vocal_scale  = req.vocal_scale;
        job.music_tokens.assign(music.begin() + start, music.begin() + end);
        job.prompt_ids = prompt_ids;
        job.lyric_ids  = lyric_ids;
        job.reference.assign(latent.begin() + (size_t) start * LATENT_DIM, latent.begin() + (size_t) (start + overlap) * LATENT_DIM);
        job.seed    = req.seed;
        job.redo    = std::min(overlap, req.redo);
        job.steps   = req.steps;
        job.sampler = req.sampler;
        std::vector<float> window_latent, pcm;
        const double       began_window = since();
        {
            Turn turn(turns_);
            window_latent = audio_.denoise(job);
            if (cancelled()) throw Cancelled();
            pcm = audio_.decode(window_latent, end - start, committed - (int64_t) start * SAMPLES_PER_FRAME, false);
        }
        worked += since() - began_window;
        windows++;
        const size_t frames = pcm.size() / 2;
        const size_t fade   = std::min(pending.size() / 2, frames);
        for (size_t i = 0; i < fade; i++) {
            const float w = fade > 1 ? (float) i / (float) (fade - 1) : 0.0f;
            for (int c = 0; c < 2; c++) pcm[i * 2 + c] = (1 - w) * pending[i * 2 + c] + w * pcm[i * 2 + c];
        }
        const int64_t stable = (int64_t) (final ? end : std::max(0, end - hold)) * SAMPLES_PER_FRAME;
        const size_t  count  = (size_t) std::min<int64_t>((int64_t) frames, std::max<int64_t>(0, stable - committed));
        publish(pcm.data(), count);
        committed += (int64_t) count;
        pending.assign(pcm.begin() + count * 2, pcm.end());
        latent.resize((size_t) start * LATENT_DIM);
        latent.insert(latent.end(), window_latent.begin(), window_latent.end());
        progress("render", (int) (committed / SAMPLES_PER_FRAME), std::max(available, (int) (committed / SAMPLES_PER_FRAME)));
        fprintf(stderr, "[flash] feed window %d: frames %d to %d, %.2f s of work, %.1f s of audio out at %.1f s\n", windows, start, end, since() - began_window,
                (double) committed / SAMPLE_RATE, since());
        if (final) break;
    }
    if (cancelled()) throw Cancelled();
    publish(pending.data(), pending.size() / 2);
    if (music.empty()) throw std::runtime_error("the feed ended before any music tokens came in");
    fprintf(stderr, "[flash] feed render: %zu tokens, %d windows, first audio %.2f s, %.1f s working, %.1f s waiting on tokens\n", music.size(), windows, first_audio, worked, waited);
    result.music_tokens = music;
    if (req.latents) result.latent = latent;
    result.pcm = std::move(pcm_out);
    return result;
}

std::string plan_caption(const std::string & caption) {
    return yaml_caption(caption);
}

std::map<std::string, std::string> read_plan(const std::string & plan) {
    return parse_plan(plan);
}

std::string chat_prompt(const std::string & user) {
    return build_chat_prompt(user);
}

std::string user_lyrics(const std::string & lyrics) {
    return prepare_user_prompt("-", lyrics).substr(strlen("# Caption\n-\n\n"));
}

}  // namespace flash
