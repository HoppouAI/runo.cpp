#include "common/gguf_file.h"

#include "common/log.h"

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace yue2 {

GgufFile::~GgufFile() {
    close();
}

void GgufFile::close() {
    if (gguf_) {
        gguf_free(gguf_);
        gguf_ = nullptr;
    }
    if (meta_) {
        ggml_free(meta_);
        meta_ = nullptr;
    }
#ifdef _WIN32
    if (map_) {
        UnmapViewOfFile(map_);
    }
    if (os_handle_b_) {
        CloseHandle((HANDLE) os_handle_b_);
    }
    if (os_handle_a_ && os_handle_a_ != INVALID_HANDLE_VALUE) {
        CloseHandle((HANDLE) os_handle_a_);
    }
#else
    if (map_) {
        munmap((void *) map_, size_);
    }
    if (os_handle_a_) {
        ::close((int) (intptr_t) os_handle_a_ - 1);
    }
#endif
    map_         = nullptr;
    os_handle_a_ = nullptr;
    os_handle_b_ = nullptr;
    size_        = 0;
}

bool GgufFile::open(const std::string & path, std::string * err) {
    close();
    path_ = path;
#ifdef _WIN32
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    LARGE_INTEGER li;
    GetFileSizeEx(fh, &li);
    size_        = (size_t) li.QuadPart;
    HANDLE mh    = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    os_handle_a_ = fh;
    os_handle_b_ = mh;
    if (!mh) {
        if (err) *err = "CreateFileMapping failed for " + path;
        close();
        return false;
    }
    map_ = (const uint8_t *) MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!map_) {
        if (err) *err = "MapViewOfFile failed for " + path;
        close();
        return false;
    }
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    struct stat sb;
    fstat(fd, &sb);
    size_        = (size_t) sb.st_size;
    os_handle_a_ = (void *) (intptr_t) (fd + 1);
    map_         = (const uint8_t *) mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map_ == MAP_FAILED) {
        map_ = nullptr;
        if (err) *err = "mmap failed for " + path;
        close();
        return false;
    }
#endif
    struct gguf_init_params params = { true, &meta_ };
    gguf_                          = gguf_init_from_file(path.c_str(), params);
    if (!gguf_) {
        if (err) *err = "not a valid GGUF file: " + path;
        close();
        return false;
    }
    data_offset_ = gguf_get_data_offset(gguf_);
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf_); i++) {
        const char *        name = gguf_get_tensor_name(gguf_, i);
        const ggml_tensor * t    = ggml_get_tensor(meta_, name);
        size_t              end  = data_offset_ + gguf_get_tensor_offset(gguf_, i) + ggml_nbytes(t);
        if (end > size_) {
            if (err) *err = path + " is truncated: tensor " + name + " runs past the end of the file";
            close();
            return false;
        }
    }
    LOG_INFO("gguf %s: %lld tensors, arch %s", path.c_str(), (long long) gguf_get_n_tensors(gguf_), arch().c_str());
    return true;
}

std::string GgufFile::arch() const {
    return get_string("general.architecture", "");
}

const struct ggml_tensor * GgufFile::tensor(const std::string & name) const {
    return meta_ ? ggml_get_tensor(meta_, name.c_str()) : nullptr;
}

const void * GgufFile::tensor_data(const std::string & name) const {
    int64_t idx = gguf_find_tensor(gguf_, name.c_str());
    if (idx < 0) {
        return nullptr;
    }
    return map_ + data_offset_ + gguf_get_tensor_offset(gguf_, idx);
}

int64_t GgufFile::n_tensors() const {
    return gguf_ ? gguf_get_n_tensors(gguf_) : 0;
}

std::string GgufFile::tensor_name(int64_t index) const {
    return gguf_get_tensor_name(gguf_, index);
}

bool GgufFile::has(const std::string & key) const {
    return gguf_ && gguf_find_key(gguf_, key.c_str()) >= 0;
}

int64_t GgufFile::get_int(const std::string & key, int64_t fallback) const {
    int64_t id = gguf_ ? gguf_find_key(gguf_, key.c_str()) : -1;
    if (id < 0) {
        return fallback;
    }
    switch (gguf_get_kv_type(gguf_, id)) {
        case GGUF_TYPE_UINT8:   return gguf_get_val_u8(gguf_, id);
        case GGUF_TYPE_INT8:    return gguf_get_val_i8(gguf_, id);
        case GGUF_TYPE_UINT16:  return gguf_get_val_u16(gguf_, id);
        case GGUF_TYPE_INT16:   return gguf_get_val_i16(gguf_, id);
        case GGUF_TYPE_UINT32:  return gguf_get_val_u32(gguf_, id);
        case GGUF_TYPE_INT32:   return gguf_get_val_i32(gguf_, id);
        case GGUF_TYPE_UINT64:  return (int64_t) gguf_get_val_u64(gguf_, id);
        case GGUF_TYPE_INT64:   return gguf_get_val_i64(gguf_, id);
        case GGUF_TYPE_FLOAT32: return (int64_t) gguf_get_val_f32(gguf_, id);
        case GGUF_TYPE_FLOAT64: return (int64_t) gguf_get_val_f64(gguf_, id);
        case GGUF_TYPE_BOOL:    return gguf_get_val_bool(gguf_, id);
        default:                return fallback;
    }
}

double GgufFile::get_float(const std::string & key, double fallback) const {
    int64_t id = gguf_ ? gguf_find_key(gguf_, key.c_str()) : -1;
    if (id < 0) {
        return fallback;
    }
    switch (gguf_get_kv_type(gguf_, id)) {
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(gguf_, id);
        case GGUF_TYPE_FLOAT64: return gguf_get_val_f64(gguf_, id);
        default:                return (double) get_int(key, (int64_t) fallback);
    }
}

bool GgufFile::get_bool(const std::string & key, bool fallback) const {
    return get_int(key, fallback ? 1 : 0) != 0;
}

std::string GgufFile::get_string(const std::string & key, const std::string & fallback) const {
    int64_t id = gguf_ ? gguf_find_key(gguf_, key.c_str()) : -1;
    if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_STRING) {
        return fallback;
    }
    return gguf_get_val_str(gguf_, id);
}

std::vector<int64_t> GgufFile::get_int_array(const std::string & key) const {
    std::vector<int64_t> out;
    int64_t              id = gguf_ ? gguf_find_key(gguf_, key.c_str()) : -1;
    if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY) {
        return out;
    }
    size_t          n    = gguf_get_arr_n(gguf_, id);
    enum gguf_type  type = gguf_get_arr_type(gguf_, id);
    const uint8_t * data = (const uint8_t *) gguf_get_arr_data(gguf_, id);
    for (size_t i = 0; i < n; i++) {
        switch (type) {
            case GGUF_TYPE_INT32:  out.push_back(((const int32_t *) data)[i]); break;
            case GGUF_TYPE_UINT32: out.push_back(((const uint32_t *) data)[i]); break;
            case GGUF_TYPE_INT64:  out.push_back(((const int64_t *) data)[i]); break;
            case GGUF_TYPE_UINT64: out.push_back((int64_t) ((const uint64_t *) data)[i]); break;
            case GGUF_TYPE_INT16:  out.push_back(((const int16_t *) data)[i]); break;
            case GGUF_TYPE_UINT16: out.push_back(((const uint16_t *) data)[i]); break;
            case GGUF_TYPE_INT8:   out.push_back(((const int8_t *) data)[i]); break;
            case GGUF_TYPE_UINT8:  out.push_back(((const uint8_t *) data)[i]); break;
            default:               return out;
        }
    }
    return out;
}

std::vector<float> GgufFile::get_float_array(const std::string & key) const {
    std::vector<float> out;
    int64_t            id = gguf_ ? gguf_find_key(gguf_, key.c_str()) : -1;
    if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY) {
        return out;
    }
    size_t         n    = gguf_get_arr_n(gguf_, id);
    enum gguf_type type = gguf_get_arr_type(gguf_, id);
    const void *   data = gguf_get_arr_data(gguf_, id);
    for (size_t i = 0; i < n; i++) {
        if (type == GGUF_TYPE_FLOAT32) {
            out.push_back(((const float *) data)[i]);
        } else if (type == GGUF_TYPE_FLOAT64) {
            out.push_back((float) ((const double *) data)[i]);
        } else {
            return out;
        }
    }
    return out;
}

std::vector<std::string> GgufFile::get_string_array(const std::string & key) const {
    std::vector<std::string> out;
    int64_t                  id = gguf_ ? gguf_find_key(gguf_, key.c_str()) : -1;
    if (id < 0 || gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gguf_, id) != GGUF_TYPE_STRING) {
        return out;
    }
    size_t n = gguf_get_arr_n(gguf_, id);
    for (size_t i = 0; i < n; i++) {
        out.emplace_back(gguf_get_arr_str(gguf_, id, i));
    }
    return out;
}

}  // namespace yue2
