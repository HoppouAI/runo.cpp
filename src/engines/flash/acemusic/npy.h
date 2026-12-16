#pragma once
// npy.h: read and write the float32 .npy arrays the coordinator exchanges with its workers
//
// The coordinator saves latents and PCM with numpy.save: little-endian float32, C order,
// one or two dimensions. Only that form is handled.

#include "../../fatal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct NpyArray {
    std::vector<int64_t> shape;
    std::vector<float>   data;
};

static NpyArray npy_read(const char * path) {
    FILE * file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "[npy] FATAL: cannot open %s\n", path);
        runo::fatal();
    }
    unsigned char head[10];
    size_t        got    = fread(head, 1, 10, file);
    // Version 1 stores the header length in two bytes, later versions in four.
    size_t        length = head[8] | ((size_t) head[9] << 8);
    if (head[6] > 1) {
        unsigned char more[2];
        got += fread(more, 1, 2, file);
        length |= ((size_t) more[0] << 16) | ((size_t) more[1] << 24);
    }
    std::string header(length, '\0');
    got += fread(&header[0], 1, length, file);

    NpyArray array;
    size_t   open  = header.find('(', header.find("'shape'"));
    size_t   close = header.find(')', open);
    size_t   count = 1;
    for (size_t at = open + 1; at < close;) {
        char *    end;
        long long value = strtoll(header.c_str() + at, &end, 10);
        if (end == header.c_str() + at) {
            break;
        }
        array.shape.push_back(value);
        count *= (size_t) value;
        at = (size_t) (end - header.c_str()) + 1;
    }
    array.data.resize(count);
    got += fread(array.data.data(), sizeof(float), count, file);
    (void) got;
    fclose(file);
    return array;
}

// Integer arrays (token ids): little-endian int32 or int64 of any shape, flattened.
static std::vector<int32_t> npy_read_ints(const char * path) {
    FILE * file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "[npy] FATAL: cannot open %s\n", path);
        runo::fatal();
    }
    unsigned char head[12];
    size_t        got    = fread(head, 1, 10, file);
    size_t        length = head[8] | ((size_t) head[9] << 8);
    if (head[6] > 1) {
        got += fread(head + 10, 1, 2, file);
        length |= ((size_t) head[10] << 16) | ((size_t) head[11] << 24);
    }
    std::string header(length, '\0');
    got += fread(&header[0], 1, length, file);
    const bool           wide = header.find("<i8") != std::string::npos;
    std::vector<int32_t> values;
    int64_t              value64;
    int32_t              value32;
    while (wide ? fread(&value64, sizeof(value64), 1, file) == 1 : fread(&value32, sizeof(value32), 1, file) == 1) {
        values.push_back(wide ? (int32_t) value64 : value32);
    }
    (void) got;
    fclose(file);
    return values;
}

static void npy_write(const char * path, const float * data, const std::vector<int64_t> & shape) {
    std::string dims;
    size_t      count = 1;
    for (int64_t value : shape) {
        dims += std::to_string(value) + ",";
        count *= (size_t) value;
    }
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
    // The data starts on a 64-byte boundary: 10 bytes of preamble, the header, a newline.
    header.append(63 - (10 + header.size()) % 64, ' ');
    header.push_back('\n');
    FILE *              file       = fopen(path, "wb");
    const unsigned char preamble[] = { 0x93,
                                       'N',
                                       'U',
                                       'M',
                                       'P',
                                       'Y',
                                       1,
                                       0,
                                       (unsigned char) (header.size() & 0xff),
                                       (unsigned char) (header.size() >> 8) };
    fwrite(preamble, 1, sizeof(preamble), file);
    fwrite(header.data(), 1, header.size(), file);
    fwrite(data, sizeof(float), count, file);
    fclose(file);
}
