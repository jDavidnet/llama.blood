// Read-only view of a GGUF model in one or more files. Every offset is checked against the file size.
#pragma once
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <stdint.h>
#include <string.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

[[noreturn]] static void die(const std::string &why) { throw std::runtime_error(why); }

struct Bytes { const uint8_t *p; size_t n; };

static Bytes map_file(const std::string &path) {
#ifdef _WIN32
    wchar_t wide[4096];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, wide, 4096)) die("invalid path " + path);
    HANDLE file = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) die("cannot open " + path);
    LARGE_INTEGER size;
    const bool sized = GetFileSizeEx(file, &size);
    HANDLE map = sized ? CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    CloseHandle(file);
    void *p = map ? MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (map) CloseHandle(map);
    if (!p) die("cannot map " + path);
    return {(const uint8_t *)p, (size_t)size.QuadPart};
#else
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (fd < 0) die("cannot open " + path);
    void *p = fstat(fd, &st) == 0 && st.st_size > 0 ? mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    if (p == MAP_FAILED) die("cannot map " + path);
    return {(const uint8_t *)p, (size_t)st.st_size};
#endif
}

// n is the length of a row and m the number of rows, with all higher dimensions in m.
struct Tensor { const uint8_t *p; size_t bytes; int type; size_t n, m; };

struct Gguf {
    std::unordered_map<std::string, Tensor> tensors;
    std::unordered_map<std::string, double> numbers;
    std::unordered_map<std::string, std::string> strings;
    std::unordered_map<std::string, std::vector<int64_t>> lists; // integer lists of at most 1024 entries

    // Opens `path`, and the other files of a split model when it is named *-00001-of-0000N.gguf.
    explicit Gguf(const std::string &path) {
        read(path);
        const auto split = numbers.find("split.count");
        const size_t files = split == numbers.end() ? 1 : (size_t)split->second, at = path.rfind("-00001-of-");
        if (files < 2) return;
        if (files > 99999 || at == std::string::npos) die("a split model opens by its first file, *-00001-of-0000N.gguf");
        for (size_t i = 2; i <= files; i++) {
            char no[8];
            snprintf(no, sizeof no, "%05u", (unsigned)i);
            std::string next = path;
            read(next.replace(at + 1, 5, no));
        }
        const auto count = numbers.find("split.tensors.count");
        if (count != numbers.end() && count->second != (double)tensors.size()) die("the model files hold a wrong number of tensors");
    }

    double number(const std::string &key) const {
        const auto it = numbers.find(key);
        if (it == numbers.end()) die("missing GGUF key " + key);
        return it->second;
    }

private:
    Bytes f{};
    size_t at = 0;

    const uint8_t *take(size_t n) {
        if (n > f.n - at) die("truncated GGUF header");
        at += n;
        return f.p + at - n;
    }
    template <class T> T get() { T v; memcpy(&v, take(sizeof v), sizeof v); return v; }
    std::string text() { const uint64_t n = get<uint64_t>(); return std::string((const char *)take(n), n); }

    // One number of a GGUF value type.
    double scalar(uint32_t type) {
        switch (type) {
            case 0: case 7: return get<uint8_t>();
            case 1: return get<int8_t>();
            case 2: return get<uint16_t>();
            case 3: return get<int16_t>();
            case 4: return get<uint32_t>();
            case 5: return get<int32_t>();
            case 6: return get<float>();
            case 10: return (double)get<uint64_t>();
            case 11: return (double)get<int64_t>();
            case 12: return get<double>();
        }
        die("unknown GGUF value type");
    }
    void value(const std::string &key) {
        const uint32_t type = get<uint32_t>();
        if (type == 8) { strings.emplace(key, text()); return; }
        if (type != 9) { numbers.emplace(key, scalar(type)); return; }
        const uint32_t of = get<uint32_t>();
        const uint64_t n = get<uint64_t>();
        const bool keep = n <= 1024 && (of == 4 || of == 5 || of == 10 || of == 11);
        std::vector<int64_t> list;
        for (uint64_t i = 0; i < n; i++) {
            if (of == 8) take(get<uint64_t>());
            // Doubles cannot hold every 64-bit integer.
            else if (of == 10 || of == 11) { const int64_t v = get<int64_t>(); if (keep) list.push_back(v); }
            else { const double v = scalar(of); if (keep) list.push_back((int64_t)v); }
        }
        if (keep) lists.emplace(key, std::move(list));
    }
    static size_t row_bytes(int type, size_t n) {
        size_t block, bytes;
        switch (type) {
            case 0: block = 1; bytes = 4; break;       // F32
            case 1: case 30: block = 1; bytes = 2; break; // F16, BF16
            case 8: block = 32; bytes = 34; break;     // Q8_0
            case 12: block = 256; bytes = 144; break;  // Q4_K
            case 20: block = 32; bytes = 18; break;    // IQ4_NL
            default: return 0; // Refused when somebody asks for the tensor.
        }
        return n % block ? 0 : n / block * bytes;
    }
    void read(const std::string &path) {
        f = map_file(path);
        at = 0;
        numbers.erase("general.alignment"); // every file has its own
        if (f.n < 24 || memcmp(take(4), "GGUF", 4) || get<uint32_t>() != 3) die("not a GGUF version 3 file: " + path);
        const uint64_t n_tensors = get<uint64_t>(), n_keys = get<uint64_t>();
        for (uint64_t i = 0; i < n_keys; i++) { const std::string key = text(); value(key); }
        struct Entry { std::string name; Tensor t; uint64_t off; };
        std::vector<Entry> list;
        for (uint64_t i = 0; i < n_tensors; i++) {
            Entry e{text(), {}, 0};
            const uint32_t dims = get<uint32_t>();
            if (dims < 1 || dims > 4) die("bad shape of " + e.name);
            e.t.n = get<uint64_t>();
            e.t.m = 1;
            for (uint32_t d = 1; d < dims; d++) {
                const uint64_t size = get<uint64_t>();
                if (size && e.t.m > (1ULL << 40) / size) die("bad shape of " + e.name);
                e.t.m *= size;
            }
            e.t.type = get<int32_t>();
            e.off = get<uint64_t>();
            if (e.t.n > 1ULL << 32) die("bad shape of " + e.name);
            const size_t row = row_bytes(e.t.type, e.t.n);
            if (row && e.t.m > f.n / row) die(e.name + " is larger than its file");
            e.t.bytes = row * e.t.m;
            list.push_back(std::move(e));
        }
        const auto align_key = numbers.find("general.alignment");
        const size_t align = align_key == numbers.end() ? 32 : (size_t)align_key->second;
        if (!align || align > 1 << 20) die("bad GGUF alignment");
        const size_t base = (at + align - 1) / align * align;
        for (Entry &e : list) {
            if (base > f.n || e.off > f.n - base || e.t.bytes > f.n - base - e.off) die(e.name + " is outside its file");
            e.t.p = f.p + base + e.off;
            if (!tensors.emplace(e.name, e.t).second) die("two tensors named " + e.name);
        }
    }
};
