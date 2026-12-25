#include "config.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace fht {
namespace {

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

}  // namespace

void Config::parse(const std::string& text) {
    std::map<std::string, std::string> values;
    std::vector<std::string> warnings;
    std::istringstream in(text);
    std::string line;
    int n = 0;
    while (std::getline(in, line)) {
        ++n;
        // Inline comments: " # ..." (a '#' preceded by whitespace) or a line starting with '#'.
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '#' && (i == 0 || std::isspace(static_cast<unsigned char>(line[i - 1])))) {
                line.resize(i);
                break;
            }
        }
        line = trim(line);
        if (line.empty()) continue;
        size_t eq = line.find('=');
        if (eq == std::string::npos) {
            warnings.push_back("line " + std::to_string(n) + ": no '=' in \"" + line + "\"");
            continue;
        }
        std::string key = trim(line.substr(0, eq));
        std::string value = trim(line.substr(eq + 1));
        if (key.empty()) {
            warnings.push_back("line " + std::to_string(n) + ": empty key");
            continue;
        }
        values[key] = value;  // later lines win
    }
    std::lock_guard<std::mutex> l(m_);
    d_.values = std::move(values);
    d_.warnings = std::move(warnings);
}

bool Config::load(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    parse(ss.str());
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(path, ec);
    std::lock_guard<std::mutex> l(m_);
    d_.path = path;
    d_.mtime = t;
    return true;
}

bool Config::reload_if_changed() {
    std::filesystem::path path;
    std::filesystem::file_time_type was;
    {
        std::lock_guard<std::mutex> l(m_);
        path = d_.path;
        was = d_.mtime;
    }
    if (path.empty()) return false;
    std::error_code ec;
    auto t = std::filesystem::last_write_time(path, ec);
    if (ec || t == was) return false;
    return load(path);
}

Config::Data Config::snapshot() const {
    std::lock_guard<std::mutex> l(m_);
    return d_;
}

Config::Config(const Config& other) : d_(other.snapshot()) {}

Config& Config::operator=(const Config& other) {
    if (this == &other) return *this;
    Data copy = other.snapshot();  // never both locks at once
    std::lock_guard<std::mutex> l(m_);
    d_ = std::move(copy);
    return *this;
}

bool Config::has(const std::string& key) const {
    std::lock_guard<std::mutex> l(m_);
    return d_.values.count(key) != 0;
}

void Config::set(const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> l(m_);
    d_.values[key] = value;
}

std::vector<std::string> Config::warnings() const {
    std::lock_guard<std::mutex> l(m_);
    return d_.warnings;
}

void Config::note_requested(const Config& other) const {
    const auto keys = other.snapshot().requested;
    std::lock_guard<std::mutex> l(m_);
    d_.requested.insert(keys.begin(), keys.end());
}

std::optional<std::string> Config::find(const std::string& key) const {
    std::lock_guard<std::mutex> l(m_);
    d_.requested.insert(key);
    auto it = d_.values.find(key);
    if (it == d_.values.end()) return std::nullopt;
    return it->second;
}

void Config::warn(std::string text) const {
    std::lock_guard<std::mutex> l(m_);
    d_.warnings.push_back(std::move(text));
}

double Config::get_double(const std::string& key, double def) const {
    const auto v = find(key);
    if (!v) return def;
    char* end = nullptr;
    double d = std::strtod(v->c_str(), &end);
    if (end == v->c_str() || *end != '\0') {
        warn(key + ": \"" + *v + "\" is not a number, using " + std::to_string(def));
        return def;
    }
    return d;
}

int Config::get_int(const std::string& key, int def) const {
    const auto v = find(key);
    if (!v) return def;
    char* end = nullptr;
    long l = std::strtol(v->c_str(), &end, 10);
    if (end == v->c_str() || *end != '\0') {
        warn(key + ": \"" + *v + "\" is not a whole number, using " + std::to_string(def));
        return def;
    }
    return static_cast<int>(l);
}

bool Config::get_bool(const std::string& key, bool def) const {
    const auto v = find(key);
    if (!v) return def;
    std::string s = lower(*v);
    if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
    if (s == "0" || s == "false" || s == "no" || s == "off") return false;
    warn(key + ": \"" + *v + "\" is not 0/1, using " + (def ? "1" : "0"));
    return def;
}

std::string Config::get_string(const std::string& key, const std::string& def) const {
    const auto v = find(key);
    return v ? *v : def;
}

std::string Config::get_path(const std::string& key, const std::string& def) const {
    std::string p = get_string(key, def);
    if (p.rfind("~/", 0) == 0) {
        const char* home = std::getenv("HOME");
        if (home) p = std::string(home) + p.substr(1);
    }
    return p;
}

std::vector<std::string> Config::unknown_keys() const {
    std::lock_guard<std::mutex> l(m_);
    std::vector<std::string> out;
    for (const auto& [k, v] : d_.values)
        if (!d_.requested.count(k)) out.push_back(k);
    return out;
}

std::vector<std::string> Config::unreported_unknown_keys() const {
    std::vector<std::string> out;
    const auto unknown = unknown_keys();
    std::lock_guard<std::mutex> l(m_);
    for (const auto& k : unknown)
        if (d_.reported.insert("key:" + k).second) out.push_back(k);
    return out;
}

std::vector<std::string> Config::unreported_warnings() const {
    std::lock_guard<std::mutex> l(m_);
    std::vector<std::string> out;
    for (const auto& w : d_.warnings)
        if (d_.reported.insert("warn:" + w).second) out.push_back(w);
    return out;
}

}  // namespace fht
