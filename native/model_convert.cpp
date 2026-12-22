// Stemline native model preparation tool.
//
// Converts original PyTorch checkpoints published by the model authors into
// the MLX safetensors layout consumed by Stemline's native helpers. This is a
// build/install-time, pure C++ tool: it reads the ZIP/pickle serialization
// directly and never imports Python or PyTorch.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

uint16_t readLE16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
uint32_t readLE32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// ---------------------------------------------------------------------------
// Read-only memory map of the checkpoint archive. Torch writes every entry
// with compression method 0 ("stored"), so no inflate implementation is needed.
// ---------------------------------------------------------------------------
class CheckpointArchive {
public:
    struct Entry {
        const uint8_t* bytes = nullptr;
        uint64_t size = 0;
    };

    explicit CheckpointArchive(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open checkpoint " + path + ": " + std::strerror(errno));
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < 22) {
            ::close(fd);
            fd = -1;
            throw std::runtime_error("checkpoint is too small or unreadable: " + path);
        }
        size = static_cast<size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            ::close(fd);
            fd = -1;
            throw std::runtime_error("cannot map checkpoint " + path + ": " + std::strerror(errno));
        }
        data = static_cast<const uint8_t*>(mapped);
        parseCentralDirectory(path);
    }

    ~CheckpointArchive() {
        if (data) ::munmap(const_cast<uint8_t*>(data), size);
        if (fd >= 0) ::close(fd);
    }
    CheckpointArchive(const CheckpointArchive&) = delete;
    CheckpointArchive& operator=(const CheckpointArchive&) = delete;

    Entry entry(const std::string& name) const {
        auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("checkpoint archive is missing " + name);
        return it->second;
    }

    std::string picklePath() const {
        for (const auto& [name, entry] : entries) {
            if (name == "data.pkl" || (name.size() > 9 && name.compare(name.size() - 9, 9, "/data.pkl") == 0)) return name;
        }
        throw std::runtime_error("checkpoint archive has no data.pkl");
    }

    std::string prefix() const {
        const std::string pickle = picklePath();
        const size_t slash = pickle.rfind('/');
        return slash == std::string::npos ? std::string() : pickle.substr(0, slash + 1);
    }

    size_t entryCount() const { return entries.size(); }

private:
    void parseCentralDirectory(const std::string& path) {
        const size_t minimum = size > 65557 ? size - 65557 : 0;
        size_t eocd = std::numeric_limits<size_t>::max();
        for (size_t p = size - 22 + 1; p-- > minimum;) {
            if (readLE32(data + p) == 0x06054b50u) { eocd = p; break; }
        }
        if (eocd == std::numeric_limits<size_t>::max()) throw std::runtime_error("not a ZIP/torch checkpoint archive: " + path);
        const uint16_t diskEntries = readLE16(data + eocd + 8);
        const uint16_t totalEntries = readLE16(data + eocd + 10);
        const uint32_t cdSize = readLE32(data + eocd + 12);
        const uint32_t cdOffset = readLE32(data + eocd + 16);
        if (diskEntries != totalEntries || totalEntries == 0xffff || cdOffset == 0xffffffffu)
            throw std::runtime_error("multi-disk or ZIP64 checkpoints are not supported");
        if (uint64_t(cdOffset) + cdSize > size) throw std::runtime_error("ZIP central directory is outside the checkpoint");
        size_t p = cdOffset;
        for (uint32_t index = 0; index < totalEntries; ++index) {
            if (p + 46 > size || readLE32(data + p) != 0x02014b50u) throw std::runtime_error("corrupt ZIP central directory");
            const uint16_t method = readLE16(data + p + 10);
            const uint32_t compressed = readLE32(data + p + 20);
            const uint32_t uncompressed = readLE32(data + p + 24);
            const uint16_t nameLength = readLE16(data + p + 28);
            const uint16_t extraLength = readLE16(data + p + 30);
            const uint16_t commentLength = readLE16(data + p + 32);
            const uint32_t localOffset = readLE32(data + p + 42);
            if (p + 46 + nameLength > size) throw std::runtime_error("corrupt ZIP entry name");
            std::string name(reinterpret_cast<const char*>(data + p + 46), nameLength);
            if (method != 0 || compressed != uncompressed) throw std::runtime_error("compressed checkpoint entries are not supported: " + name);
            if (uint64_t(localOffset) + 30 > size || readLE32(data + localOffset) != 0x04034b50u)
                throw std::runtime_error("corrupt ZIP local header for " + name);
            const uint16_t localName = readLE16(data + localOffset + 26);
            const uint16_t localExtra = readLE16(data + localOffset + 28);
            const uint64_t begin = uint64_t(localOffset) + 30 + localName + localExtra;
            if (begin + uncompressed > size) throw std::runtime_error("ZIP entry exceeds checkpoint size: " + name);
            entries.emplace(std::move(name), Entry{data + begin, uncompressed});
            p += 46 + nameLength + extraLength + commentLength;
        }
    }

    int fd = -1;
    const uint8_t* data = nullptr;
    size_t size = 0;
    std::unordered_map<std::string, Entry> entries;
};

// ---------------------------------------------------------------------------
// Minimal Python pickle protocol 2 reader. PyTorch's legacy zip serialization
// stores a state dictionary of `_rebuild_tensor_v2(storage, offset, shape,
// stride, ...)` calls. Only the opcodes used by those archives are accepted;
// BUILD payloads for unrelated training metadata are parsed and discarded.
// ---------------------------------------------------------------------------
struct Value;
using Val = std::shared_ptr<Value>;

struct Value {
    enum class Kind { None, Bool, Int, Float, Text, Tuple, List, Dict, Global, Storage, Tensor, Unknown };
    Kind kind = Kind::Unknown;
    bool boolean = false;
    int64_t integer = 0;
    double real = 0.0;
    std::string text;
    std::string name;
    std::vector<Val> items;
    std::vector<std::pair<Val, Val>> entries;
    std::string storageKey;
    std::string dtype;
    uint64_t numel = 0;
    Val storage;
    int64_t offset = 0;
    std::vector<int64_t> shape;
    std::vector<int64_t> stride;
};

Val makeValue(Value::Kind kind) {
    auto v = std::make_shared<Value>();
    v->kind = kind;
    return v;
}
Val makeInt(int64_t n) { auto v = makeValue(Value::Kind::Int); v->integer = n; return v; }
Val makeUnknown() { return makeValue(Value::Kind::Unknown); }

const Val& dictGet(const Val& dict, const std::string& key) {
    static const Val missing;
    if (!dict) return missing;
    for (const auto& [k, v] : dict->entries)
        if (k->kind == Value::Kind::Text && k->text == key) return v;
    return missing;
}

class PickleReader {
public:
    PickleReader(const uint8_t* bytes, size_t length) : data(bytes), size(length) {}

    Val read() {
        while (pos < size) {
            const uint8_t op = data[pos++];
            switch (op) {
                case 0x80: need(2); require(data[pos++] == 2, "only pickle protocol 2 is supported"); break;       // PROTO
                case 0x2e: return take();                                                                           // STOP
                case 0x28: marks.push_back(stack.size()); break;                                                    // MARK
                case 0x4e: stack.push_back(makeValue(Value::Kind::None)); break;                                    // NONE
                case 0x88: { auto v = makeValue(Value::Kind::Bool); v->boolean = true; stack.push_back(v); break; } // NEWTRUE
                case 0x89: { auto v = makeValue(Value::Kind::Bool); stack.push_back(v); break; }                    // NEWFALSE
                case 0x4a: stack.push_back(makeInt(int32_t(readLE32(ptr(4))))); pos += 4; break;                 // BININT
                case 0x4b: need(1); stack.push_back(makeInt(data[pos++])); break;                                  // BININT1
                case 0x4d: need(2); stack.push_back(makeInt(readLE16(data + pos))); pos += 2; break;              // BININT2
                case 0x47: {                                                                                      // BINFLOAT
                    need(8);
                    uint64_t bits = 0;
                    for (int i = 0; i < 8; ++i) bits = (bits << 8) | data[pos++];
                    double d;
                    std::memcpy(&d, &bits, 8);
                    auto v = makeValue(Value::Kind::Float);
                    v->real = d;
                    stack.push_back(v);
                    break;
                }
                case 0x58: {                                                                                      // BINUNICODE
                    const uint32_t n = readLE32(ptr(4)); pos += 4; need(n);
                    auto v = makeValue(Value::Kind::Text);
                    v->text.assign(reinterpret_cast<const char*>(data + pos), n);
                    pos += n;
                    stack.push_back(v);
                    break;
                }
                case 0x55: {                                                                                      // SHORT_BINSTRING
                    need(1); const size_t n = data[pos++]; need(n);
                    auto v = makeValue(Value::Kind::Text);
                    v->text.assign(reinterpret_cast<const char*>(data + pos), n);
                    pos += n;
                    stack.push_back(v);
                    break;
                }
                case 0x54: {                                                                                      // BINSTRING
                    const uint32_t n = readLE32(ptr(4)); pos += 4; need(n);
                    auto v = makeValue(Value::Kind::Text);
                    v->text.assign(reinterpret_cast<const char*>(data + pos), n);
                    pos += n;
                    stack.push_back(v);
                    break;
                }
                case 0x63: {                                                                                      // GLOBAL
                    auto v = makeValue(Value::Kind::Global);
                    v->text = readLine();
                    v->name = readLine();
                    stack.push_back(v);
                    break;
                }
                case 0x29: stack.push_back(makeValue(Value::Kind::Tuple)); break;                                  // EMPTY_TUPLE
                case 0x74: {                                                                                      // TUPLE
                    const size_t begin = popMark();
                    auto tuple = makeValue(Value::Kind::Tuple);
                    tuple->items.assign(stack.begin() + static_cast<long>(begin), stack.end());
                    stack.resize(begin);
                    stack.push_back(tuple);
                    break;
                }
                case 0x85: stack.push_back(makeTuple(1)); break;                                                   // TUPLE1
                case 0x86: stack.push_back(makeTuple(2)); break;                                                   // TUPLE2
                case 0x87: stack.push_back(makeTuple(3)); break;                                                   // TUPLE3
                case 0x5d: stack.push_back(makeValue(Value::Kind::List)); break;                                  // EMPTY_LIST
                case 0x7d: stack.push_back(makeValue(Value::Kind::Dict)); break;                                  // EMPTY_DICT
                case 0x71: { need(1); remember(data[pos++], stack.back()); break; }                                      // BINPUT
                case 0x72: { const uint32_t n = readLE32(ptr(4)); pos += 4; remember(n, stack.back()); break; }         // LONG_BINPUT
                case 0x68: need(1); stack.push_back(memoAt(data[pos++])); break;                                  // BINGET
                case 0x6a: { const uint32_t n = readLE32(ptr(4)); pos += 4; stack.push_back(memoAt(n)); break; }  // LONG_BINGET
                case 0x70: { memoAt(static_cast<uint32_t>(std::stoul(readLine()))); break; }                      // PUT (unused)
                case 0x67: { const uint32_t n = std::stoul(readLine()); stack.push_back(memoAt(n)); break; }      // GET (unused)
                case 0x52: {                                                                                      // REDUCE
                    const Val args = take();
                    const Val callable = take();
                    stack.push_back(reduce(callable, args));
                    break;
                }
                case 0x62: { (void)take(); break; }                                                               // BUILD
                case 0x51: stack.push_back(persistent(take())); break;                                             // BINPERSID
                case 0x61: {                                                                                      // APPEND
                    const Val item = take();
                    require(!stack.empty() && stack.back()->kind == Value::Kind::List, "APPEND without list");
                    stack.back()->items.push_back(item);
                    break;
                }
                case 0x65: {                                                                                      // APPENDS
                    const size_t begin = popMark();
                    require(begin > 0 && stack[begin - 1]->kind == Value::Kind::List, "APPENDS without list");
                    Val list = stack[begin - 1];
                    for (size_t i = begin; i < stack.size(); ++i) list->items.push_back(stack[i]);
                    stack.resize(begin - 1);
                    stack.push_back(list);
                    break;
                }
                case 0x73: {                                                                                      // SETITEM
                    const Val value = take(), key = take();
                    require(!stack.empty() && stack.back()->kind == Value::Kind::Dict, "SETITEM without dict");
                    stack.back()->entries.emplace_back(key, value);
                    break;
                }
                case 0x75: {                                                                                      // SETITEMS
                    const size_t begin = popMark();
                    require(begin > 0 && stack[begin - 1]->kind == Value::Kind::Dict, "SETITEMS without dict");
                    require((stack.size() - begin) % 2 == 0, "SETITEMS with unpaired items");
                    Val dict = stack[begin - 1];
                    for (size_t i = begin; i < stack.size(); i += 2) dict->entries.emplace_back(stack[i], stack[i + 1]);
                    stack.resize(begin - 1);
                    stack.push_back(dict);
                    break;
                }
                case 0x30: (void)take(); break;                                                                   // POP (no mark support needed)
                case 0x31: { const Val top = take(); stack.push_back(top); break; }                              // POP_MARK approximation
                case 0x32: stack.push_back(stack.back()); break;                                                  // DUP
                case 0x94: remember(uint32_t(memo.size()), stack.back()); break;                                        // MEMOIZE (protocol 4)
                default: throw std::runtime_error("unsupported pickle opcode " + std::to_string(int(op)) + " at " + std::to_string(pos - 1));
            }
        }
        throw std::runtime_error("pickle stream ended without STOP");
    }

private:
    void need(size_t n) const { if (pos + n > size) throw std::runtime_error("truncated pickle stream"); }
    const uint8_t* ptr(size_t n) const { need(n); return data + pos; }
    static void require(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
    Val take() { require(!stack.empty(), "pickle stack underflow"); Val v = stack.back(); stack.pop_back(); return v; }
    std::string readLine() {
        std::string out;
        while (pos < size) {
            const char c = char(data[pos++]);
            if (c == '\n') return out;
            out.push_back(c);
        }
        throw std::runtime_error("unterminated pickle line");
    }
    Val makeTuple(size_t n) {
        require(stack.size() >= n, "tuple stack underflow");
        auto tuple = makeValue(Value::Kind::Tuple);
        tuple->items.assign(stack.end() - static_cast<long>(n), stack.end());
        stack.resize(stack.size() - n);
        return tuple;
    }
    size_t popMark() { require(!marks.empty(), "missing pickle MARK"); size_t m = marks.back(); marks.pop_back(); return m; }
    void remember(uint32_t index, Val value) { if (memo.size() <= index) memo.resize(index + 1); memo[index] = std::move(value); }
    Val memoAt(uint32_t index) {
        if (index >= memo.size() || !memo[index]) throw std::runtime_error("invalid pickle memo reference " + std::to_string(index));
        return memo[index];
    }
    static std::vector<int64_t> intTuple(const Val& v) {
        if (!v || v->kind != Value::Kind::Tuple) throw std::runtime_error("expected integer tuple in tensor rebuild");
        std::vector<int64_t> out;
        for (const Val& item : v->items) {
            if (item->kind != Value::Kind::Int) throw std::runtime_error("non-integer tensor dimension");
            out.push_back(item->integer);
        }
        return out;
    }
    static Val persistent(const Val& pid) {
        if (!pid || pid->kind != Value::Kind::Tuple || pid->items.size() < 5 || pid->items[0]->kind != Value::Kind::Text || pid->items[0]->text != "storage")
            throw std::runtime_error("unsupported torch persistent id");
        auto storage = makeValue(Value::Kind::Storage);
        const Val& type = pid->items[1];
        if (!type || type->kind != Value::Kind::Global) throw std::runtime_error("missing torch storage type");
        const std::string& t = type->name;
        if (t == "HalfStorage") storage->dtype = "F16";
        else if (t == "FloatStorage") storage->dtype = "F32";
        else if (t == "DoubleStorage") storage->dtype = "F64";
        else if (t == "BFloat16Storage") storage->dtype = "BF16";
        else if (t == "LongStorage") storage->dtype = "I64";
        else throw std::runtime_error("unsupported torch storage type " + t);
        if (pid->items[2]->kind != Value::Kind::Text) throw std::runtime_error("non-text storage key");
        storage->storageKey = pid->items[2]->text;
        if (pid->items[4]->kind != Value::Kind::Int) throw std::runtime_error("non-integer storage size");
        storage->numel = static_cast<uint64_t>(pid->items[4]->integer);
        return storage;
    }
    static Val reduce(const Val& callable, const Val& args) {
        if (!callable || callable->kind != Value::Kind::Global) return makeUnknown();
        if (callable->text == "collections" && callable->name == "OrderedDict") return makeValue(Value::Kind::Dict);
        if (callable->text == "torch._utils" && callable->name == "_rebuild_tensor_v2") {
            if (!args || args->kind != Value::Kind::Tuple || args->items.size() < 4) throw std::runtime_error("malformed _rebuild_tensor_v2 call");
            auto tensor = makeValue(Value::Kind::Tensor);
            tensor->storage = args->items[0];
            if (args->items[1]->kind != Value::Kind::Int) throw std::runtime_error("non-integer tensor storage offset");
            tensor->offset = args->items[1]->integer;
            tensor->shape = intTuple(args->items[2]);
            tensor->stride = intTuple(args->items[3]);
            if (!tensor->storage || tensor->storage->kind != Value::Kind::Storage || tensor->shape.size() != tensor->stride.size())
                throw std::runtime_error("malformed tensor descriptor");
            return tensor;
        }
        return makeUnknown();
    }

    const uint8_t* data;
    size_t size;
    size_t pos = 0;
    std::vector<Val> stack;
    std::vector<size_t> marks;
    std::vector<Val> memo;
};

// ---------------------------------------------------------------------------
// Tensor conversion recipes.
// ---------------------------------------------------------------------------
struct Recipe {
    std::string outputName;
    std::string sourceA;
    std::string sourceB;     // Optional second addend for fused LSTM biases.
    std::vector<int> perm;   // output dimension d comes from source dimension perm[d].
    int64_t sliceStart = 0;  // Optional slice of source dimension 0 before permuting.
    int64_t sliceCount = -1;
    std::string dtype;       // "F16" or "F32".
};

std::vector<int> identityPerm(size_t rank) {
    std::vector<int> perm(rank);
    for (size_t i = 0; i < rank; ++i) perm[i] = int(i);
    return perm;
}

struct RecipeBuilder {
    std::vector<Recipe> recipes;
    void add(const std::string& output, const std::string& source, const std::vector<int>& perm, const std::string& dtype,
             int64_t sliceStart = 0, int64_t sliceCount = -1, const std::string& secondSource = {}) {
        recipes.push_back(Recipe{output, source, secondSource, perm, sliceStart, sliceCount, dtype});
    }
    void identity(const std::string& output, const std::string& source, size_t rank, const std::string& dtype) {
        add(output, source, identityPerm(rank), dtype);
    }
    void renamedIdentity(const std::string& output, const std::string& source, const Val& state, const std::string& dtype) {
        const Val& t = dictGet(state, source);
        if (!t || t->kind != Value::Kind::Tensor) throw std::runtime_error("checkpoint is missing tensor " + source);
        identity(output, source, t->shape.size(), dtype);
    }
};

// ---------------------------------------------------------------------------
// HTDemucs 4: original Demucs training checkpoint (dict with a `state` map).
// ---------------------------------------------------------------------------
std::vector<Recipe> recipesForHtDemucs(const Val& state) {
    RecipeBuilder b;
    const std::string F16 = "F16";
    auto dconv = [&](const std::string& outPrefix, const std::string& inPrefix) {
        for (int d = 0; d < 2; ++d) {
            const std::string in = inPrefix + ".layers." + std::to_string(d), out = outPrefix + ".layers." + std::to_string(d);
            b.add(out + ".conv1.weight", in + ".0.weight", {0, 2, 1}, F16);
            b.add(out + ".conv1.bias", in + ".0.bias", {0}, F16);
            b.add(out + ".norm1.weight", in + ".1.weight", {0}, F16);
            b.add(out + ".norm1.bias", in + ".1.bias", {0}, F16);
            b.add(out + ".conv2.weight", in + ".3.weight", {0, 2, 1}, F16);
            b.add(out + ".conv2.bias", in + ".3.bias", {0}, F16);
            b.add(out + ".norm2.weight", in + ".4.weight", {0}, F16);
            b.add(out + ".norm2.bias", in + ".4.bias", {0}, F16);
            b.add(out + ".scale.scale", in + ".6.scale", {0}, F16);
        }
    };
    for (int i = 0; i < 4; ++i) {
        const std::string enc = "encoder." + std::to_string(i), tenc = "tencoder." + std::to_string(i);
        b.add(enc + ".conv.weight", enc + ".conv.weight", {0, 2, 3, 1}, F16);
        b.add(enc + ".conv.bias", enc + ".conv.bias", {0}, F16);
        b.add(enc + ".rewrite.weight", enc + ".rewrite.weight", {0, 2, 3, 1}, F16);
        b.add(enc + ".rewrite.bias", enc + ".rewrite.bias", {0}, F16);
        dconv(enc + ".dconv", enc + ".dconv");
        b.add(tenc + ".conv.weight", tenc + ".conv.weight", {0, 2, 1}, F16);
        b.add(tenc + ".conv.bias", tenc + ".conv.bias", {0}, F16);
        b.add(tenc + ".rewrite.weight", tenc + ".rewrite.weight", {0, 2, 1}, F16);
        b.add(tenc + ".rewrite.bias", tenc + ".rewrite.bias", {0}, F16);
        dconv(tenc + ".dconv", tenc + ".dconv");
    }
    for (int i = 0; i < 4; ++i) {
        const std::string dec = "decoder." + std::to_string(i), tdec = "tdecoder." + std::to_string(i);
        b.add(dec + ".conv_tr.weight", dec + ".conv_tr.weight", {1, 2, 3, 0}, F16);
        b.add(dec + ".conv_tr.bias", dec + ".conv_tr.bias", {0}, F16);
        b.add(dec + ".rewrite.weight", dec + ".rewrite.weight", {0, 2, 3, 1}, F16);
        b.add(dec + ".rewrite.bias", dec + ".rewrite.bias", {0}, F16);
        dconv(dec + ".dconv", dec + ".dconv");
        b.add(tdec + ".conv_tr.weight", tdec + ".conv_tr.weight", {1, 2, 0}, F16);
        b.add(tdec + ".conv_tr.bias", tdec + ".conv_tr.bias", {0}, F16);
        b.add(tdec + ".rewrite.weight", tdec + ".rewrite.weight", {0, 2, 1}, F16);
        b.add(tdec + ".rewrite.bias", tdec + ".rewrite.bias", {0}, F16);
        dconv(tdec + ".dconv", tdec + ".dconv");
    }
    for (const std::string base : {"crosstransformer.layers.", "crosstransformer.layers_t."}) {
        for (int i = 0; i < 5; ++i) {
            const std::string in = base + std::to_string(i) + ".", out = in;
            b.renamedIdentity(out + "norm1.weight", in + "norm1.weight", state, F16);
            b.renamedIdentity(out + "norm1.bias", in + "norm1.bias", state, F16);
            b.renamedIdentity(out + "norm2.weight", in + "norm2.weight", state, F16);
            b.renamedIdentity(out + "norm2.bias", in + "norm2.bias", state, F16);
            if (i % 2 == 0) {
                b.renamedIdentity(out + "in_proj.weight", in + "self_attn.in_proj_weight", state, F16);
                b.renamedIdentity(out + "in_proj.bias", in + "self_attn.in_proj_bias", state, F16);
                b.renamedIdentity(out + "out_proj.weight", in + "self_attn.out_proj.weight", state, F16);
                b.renamedIdentity(out + "out_proj.bias", in + "self_attn.out_proj.bias", state, F16);
            } else {
                b.renamedIdentity(out + "norm3.weight", in + "norm3.weight", state, F16);
                b.renamedIdentity(out + "norm3.bias", in + "norm3.bias", state, F16);
                const Val& w = dictGet(state, in + "cross_attn.in_proj_weight");
                if (!w || w->kind != Value::Kind::Tensor || w->shape.size() != 2 || w->shape[0] % 3 != 0)
                    throw std::runtime_error("unexpected cross-attention projection shape at " + in);
                const int64_t dim = w->shape[0] / 3;
                const char* parts[3] = {"q_proj", "k_proj", "v_proj"};
                for (int part = 0; part < 3; ++part) {
                    b.add(out + parts[part] + ".weight", in + "cross_attn.in_proj_weight", {0, 1}, F16, part * dim, dim);
                    b.add(out + parts[part] + ".bias", in + "cross_attn.in_proj_bias", {0}, F16, part * dim, dim);
                }
                b.renamedIdentity(out + "out_proj.weight", in + "cross_attn.out_proj.weight", state, F16);
                b.renamedIdentity(out + "out_proj.bias", in + "cross_attn.out_proj.bias", state, F16);
            }
            b.renamedIdentity(out + "linear1.weight", in + "linear1.weight", state, F16);
            b.renamedIdentity(out + "linear1.bias", in + "linear1.bias", state, F16);
            b.renamedIdentity(out + "linear2.weight", in + "linear2.weight", state, F16);
            b.renamedIdentity(out + "linear2.bias", in + "linear2.bias", state, F16);
            b.renamedIdentity(out + "gamma1.scale", in + "gamma_1.scale", state, F16);
            b.renamedIdentity(out + "gamma2.scale", in + "gamma_2.scale", state, F16);
            b.renamedIdentity(out + "norm_out.weight", in + "norm_out.weight", state, F16);
            b.renamedIdentity(out + "norm_out.bias", in + "norm_out.bias", state, F16);
        }
    }
    b.renamedIdentity("crosstransformer.norm_in.weight", "crosstransformer.norm_in.weight", state, F16);
    b.renamedIdentity("crosstransformer.norm_in.bias", "crosstransformer.norm_in.bias", state, F16);
    b.renamedIdentity("crosstransformer.norm_in_t.weight", "crosstransformer.norm_in_t.weight", state, F16);
    b.renamedIdentity("crosstransformer.norm_in_t.bias", "crosstransformer.norm_in_t.bias", state, F16);
    for (const char* name : {"channel_upsampler", "channel_upsampler_t", "channel_downsampler", "channel_downsampler_t"}) {
        b.add(std::string(name) + ".weight", std::string(name) + ".weight", {0, 1}, F16);
        b.renamedIdentity(std::string(name) + ".bias", std::string(name) + ".bias", state, F16);
    }
    b.renamedIdentity("freq_emb.weight", "freq_emb.embedding.weight", state, F16);
    return b.recipes;
}

// ---------------------------------------------------------------------------
// SCNet Small: original starrytong/MSST checkpoint mapped to the fork's MLX
// layout. Encoder and separation tensors are float16; all 24 decoder tensors
// stay float32, exactly like the reference worker.
// ---------------------------------------------------------------------------
std::vector<Recipe> recipesForScnet(const Val& state) {
    RecipeBuilder b;
    const std::string F16 = "F16", F32 = "F32";
    for (int enc = 0; enc < 3; ++enc) {
        const std::string p = "encoder." + std::to_string(enc) + ".";
        for (int c = 0; c < 3; ++c) {
            const std::string q = p + "SDlayer.convs." + std::to_string(c);
            b.add(q + ".weight", q + ".weight", {0, 2, 3, 1}, F16);
            b.renamedIdentity(q + ".bias", q + ".bias", state, F16);
        }
        for (int mod = 0; mod < 3; ++mod) {
            const int layers = 3 - mod;
            for (int layer = 0; layer < layers; ++layer) {
                const std::string in = p + "conv_modules." + std::to_string(mod) + ".layers." + std::to_string(layer) + ".";
                b.renamedIdentity(in + "norm1.weight", in + "0.weight", state, F16);
                b.renamedIdentity(in + "norm1.bias", in + "0.bias", state, F16);
                b.add(in + "conv1.weight", in + "1.weight", {0, 2, 1}, F16);
                b.renamedIdentity(in + "conv1.bias", in + "1.bias", state, F16);
                b.add(in + "conv2.weight", in + "3.weight", {0, 2, 1}, F16);
                b.renamedIdentity(in + "conv2.bias", in + "3.bias", state, F16);
                b.renamedIdentity(in + "norm2.weight", in + "4.weight", state, F16);
                b.renamedIdentity(in + "norm2.bias", in + "4.bias", state, F16);
                b.add(in + "conv3.weight", in + "6.weight", {0, 2, 1}, F16);
                b.renamedIdentity(in + "conv3.bias", in + "6.bias", state, F16);
            }
        }
        b.add(p + "globalconv.weight", p + "globalconv.weight", {0, 2, 3, 1}, F16);
        b.renamedIdentity(p + "globalconv.bias", p + "globalconv.bias", state, F16);
    }
    for (int dp = 0; dp < 6; ++dp) {
        const std::string p = "separation_net.dp_modules." + std::to_string(dp) + ".";
        for (int axis = 0; axis < 2; ++axis) {
            const std::string in = p + "lstm_layers." + std::to_string(axis) + ".";
            const std::string out = p + (axis == 0 ? "lstm_freq." : "lstm_time.");
            b.renamedIdentity(out + "fwd.Wx", in + "weight_ih_l0", state, F16);
            b.renamedIdentity(out + "fwd.Wh", in + "weight_hh_l0", state, F16);
            b.add(out + "fwd.bias", in + "bias_ih_l0", {0}, F16, 0, -1, in + "bias_hh_l0");
            b.renamedIdentity(out + "bwd.Wx", in + "weight_ih_l0_reverse", state, F16);
            b.renamedIdentity(out + "bwd.Wh", in + "weight_hh_l0_reverse", state, F16);
            b.add(out + "bwd.bias", in + "bias_ih_l0_reverse", {0}, F16, 0, -1, in + "bias_hh_l0_reverse");
            const std::string linIn = p + "linear_layers." + std::to_string(axis) + ".", linOut = p + (axis == 0 ? "linear_freq." : "linear_time.");
            b.renamedIdentity(linOut + "weight", linIn + "weight", state, F16);
            b.renamedIdentity(linOut + "bias", linIn + "bias", state, F16);
            const std::string normIn = p + "norm_layers." + std::to_string(axis) + ".", normOut = p + (axis == 0 ? "norm_freq." : "norm_time.");
            b.renamedIdentity(normOut + "weight", normIn + "weight", state, F16);
            b.renamedIdentity(normOut + "bias", normIn + "bias", state, F16);
        }
    }
    for (int dec = 0; dec < 3; ++dec) {
        const std::string p = "decoder." + std::to_string(dec) + ".";
        b.add(p + "0.conv.weight", p + "0.conv.weight", {0, 2, 3, 1}, F32);
        b.renamedIdentity(p + "0.conv.bias", p + "0.conv.bias", state, F32);
        for (int c = 0; c < 3; ++c) {
            const std::string q = p + "1.convtrs." + std::to_string(c);
            b.add(q + ".weight", q + ".weight", {1, 2, 3, 0}, F32);
            b.renamedIdentity(q + ".bias", q + ".bias", state, F32);
        }
    }
    return b.recipes;
}

// ---------------------------------------------------------------------------
// BS-RoFormer Vocals: every inference tensor except the 24 rotary frequency
// buffers is selected, kept in its original layout and cast to float16.
// ---------------------------------------------------------------------------
std::vector<Recipe> recipesForBsRoformer(const Val& state) {
    RecipeBuilder b;
    for (const auto& [key, value] : state->entries) {
        if (key->kind != Value::Kind::Text) continue;
        const std::string& name = key->text;
        if (name.find("rotary_embed.freqs") != std::string::npos) continue;
        if (!value || value->kind != Value::Kind::Tensor) continue;
        b.identity(name, name, value->shape.size(), "F16");
    }
    return b.recipes;
}

// ---------------------------------------------------------------------------
// MelBand RoFormer restoration models (de-reverb / de-noise): the checkpoint
// keeps the published MSST tensor names. Drop the 12 rotary frequency buffers
// and store the remaining 672 inference tensors as float16 safetensors.
// ---------------------------------------------------------------------------
std::vector<Recipe> recipesForMelBandRoformer(const Val& state) {
    RecipeBuilder b;
    for (const auto& [key, value] : state->entries) {
        if (key->kind != Value::Kind::Text) continue;
        const std::string& name = key->text;
        if (name.find("rotary_embed.freqs") != std::string::npos) continue;
        if (!value || value->kind != Value::Kind::Tensor) continue;
        b.identity(name, name, value->shape.size(), "F16");
    }
    return b.recipes;
}

// ---------------------------------------------------------------------------
// MDX23C DrumSep (TFC_TDF_net v3): 319 float32 tensors. PyTorch stores
// Conv2d weights as OIHW and ConvTranspose2d as IOHW; MLX expects OHWI for
// both. Linear and normalization tensors keep their layout. Tensor names are
// kept as published so the native MDX23C graph reads the checkpoint directly.
// ---------------------------------------------------------------------------
std::vector<Recipe> recipesForMdx23c(const Val& state) {
    RecipeBuilder b;
    const std::string F32 = "F32";
    for (const auto& [key, value] : state->entries) {
        if (key->kind != Value::Kind::Text || !value || value->kind != Value::Kind::Tensor) continue;
        const std::string& name = key->text;
        const size_t rank = value->shape.size();
        if (rank == 4) {
            const bool transposed = name.find(".upscale.conv.2.weight") != std::string::npos;
            b.add(name, name, transposed ? std::vector<int>{1, 2, 3, 0} : std::vector<int>{0, 2, 3, 1}, F32);
        } else {
            b.identity(name, name, rank, F32);
        }
    }
    return b.recipes;
}

// ---------------------------------------------------------------------------
// Numeric conversion and output.
// ---------------------------------------------------------------------------
inline uint16_t floatToHalf(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

size_t dtypeBytes(const std::string& dtype) {
    if (dtype == "F16") return 2;
    if (dtype == "F32") return 4;
    throw std::runtime_error("unsupported storage dtype " + dtype);
}

struct OutputTensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
};

class Converter {
public:
    Converter(const CheckpointArchive& archiveIn, const Val& stateIn) : archive(archiveIn), state(stateIn) {}

    std::map<std::string, OutputTensor> build(const std::vector<Recipe>& recipes, const std::string& arch) {
        std::map<std::string, OutputTensor> outputs;
        int lastPercent = -1;
        for (size_t index = 0; index < recipes.size(); ++index) {
            const Recipe& recipe = recipes[index];
            const Val tensor = dictGet(state, recipe.sourceA);
            if (!tensor || tensor->kind != Value::Kind::Tensor) throw std::runtime_error("checkpoint is missing tensor " + recipe.sourceA);
            const Val second = recipe.sourceB.empty() ? Val() : dictGet(state, recipe.sourceB);
            if (!recipe.sourceB.empty() && (!second || second->kind != Value::Kind::Tensor))
                throw std::runtime_error("checkpoint is missing tensor " + recipe.sourceB);
            if (outputs.count(recipe.outputName)) throw std::runtime_error("duplicate converted tensor " + recipe.outputName);
            outputs.emplace(recipe.outputName, convert(recipe, tensor, second));
            const int percent = int((index + 1) * 100 / recipes.size());
            if (percent != lastPercent && (percent % 5 == 0 || percent == 100)) {
                lastPercent = percent;
                std::cout << "PROGRESS " << (0.10 + 0.84 * double(index + 1) / double(recipes.size())) << " converting " << arch << " weights\n" << std::flush;
            }
        }
        return outputs;
    }

private:
    OutputTensor convert(const Recipe& recipe, const Val& tensor, const Val& second) {
        const std::string& sourceDtype = tensor->storage->dtype;
        const std::string& targetDtype = recipe.dtype;
        if (targetDtype != "F16" && targetDtype != "F32") throw std::runtime_error("unsupported target dtype " + targetDtype);
        const size_t targetBytes = dtypeBytes(targetDtype);
        std::vector<int64_t> adjusted = tensor->shape;
        if (recipe.sliceCount >= 0) {
            if (recipe.sliceStart < 0 || recipe.sliceCount < 0 || recipe.sliceStart + recipe.sliceCount > adjusted[0])
                throw std::runtime_error("slice outside tensor " + recipe.sourceA);
            adjusted[0] = recipe.sliceCount;
        }
        const size_t rank = adjusted.size();
        if (recipe.perm.size() > rank) throw std::runtime_error("invalid permutation for " + recipe.outputName);
        std::vector<bool> used(rank, false);
        OutputTensor output;
        output.dtype = targetDtype;
        uint64_t total = 1;
        for (int sourceDim : recipe.perm) {
            if (sourceDim < 0 || size_t(sourceDim) >= rank || used[size_t(sourceDim)]) throw std::runtime_error("invalid permutation for " + recipe.outputName);
            used[size_t(sourceDim)] = true;
            output.shape.push_back(static_cast<uint64_t>(adjusted[size_t(sourceDim)]));
            total *= static_cast<uint64_t>(adjusted[size_t(sourceDim)]);
        }
        for (size_t d = 0; d < rank; ++d)
            if (!used[d] && adjusted[d] != 1) throw std::runtime_error("permutation drops non-unit dimension of " + recipe.outputName);
        ArchiveBytes primary = storageBytes(*tensor->storage);
        ArchiveBytes addend;
        if (second) {
            if (second->shape != tensor->shape || !recipe.sourceB.size() || recipe.sliceCount >= 0 || second->storage->dtype != sourceDtype)
                throw std::runtime_error("invalid fused bias recipe " + recipe.outputName);
            addend = storageBytes(*second->storage);
        }
        output.bytes.resize(static_cast<size_t>(total) * targetBytes);
        uint8_t* out = output.bytes.data();
        const size_t outRank = output.shape.size();
        std::vector<uint64_t> coords(outRank, 0);
        std::vector<int64_t> sourceCoords(rank, 0);
        for (uint64_t linear = 0; linear < total; ++linear) {
            uint64_t remainder = linear;
            for (size_t d = outRank; d-- > 0;) {
                coords[d] = remainder % output.shape[d];
                remainder /= output.shape[d];
            }
            std::fill(sourceCoords.begin(), sourceCoords.end(), 0);
            for (size_t d = 0; d < outRank; ++d) {
                const size_t sd = size_t(recipe.perm[d]);
                sourceCoords[sd] = static_cast<int64_t>(coords[d]) + (sd == 0 ? recipe.sliceStart : 0);
            }
            const int64_t offset = storageOffset(*tensor, sourceCoords);
            if (sourceDtype == "F16" && targetDtype == "F16") {
                uint16_t bits;
                std::memcpy(&bits, primary.data + size_t(offset) * 2, 2);
                std::memcpy(out + size_t(linear) * 2, &bits, 2);
            } else if (sourceDtype == "F32") {
                float value;
                std::memcpy(&value, primary.data + size_t(offset) * 4, 4);
                if (second) {
                    float other;
                    const int64_t offset2 = storageOffset(*second, sourceCoords);
                    std::memcpy(&other, addend.data + size_t(offset2) * 4, 4);
                    value += other;
                }
                if (targetDtype == "F16") {
                    const uint16_t bits = floatToHalf(value);
                    std::memcpy(out + size_t(linear) * 2, &bits, 2);
                } else {
                    std::memcpy(out + size_t(linear) * 4, &value, 4);
                }
            } else {
                throw std::runtime_error("unsupported source/target dtype pair for " + recipe.outputName);
            }
        }
        return output;
    }

    struct ArchiveBytes {
        const uint8_t* data = nullptr;
        uint64_t bytes = 0;
    };
    ArchiveBytes storageBytes(const Value& storage) const {
        if (storage.kind != Value::Kind::Storage || storage.storageKey.find('/') != std::string::npos || storage.storageKey.find("..") != std::string::npos)
            throw std::runtime_error("invalid storage reference");
        const auto entry = archive.entry(archive.prefix() + "data/" + storage.storageKey);
        const uint64_t expected = storage.numel * dtypeBytes(storage.dtype);
        if (entry.size < expected || entry.size != expected)
            throw std::runtime_error("storage " + storage.storageKey + " size mismatch");
        return {entry.bytes, entry.size};
    }
    static int64_t storageOffset(const Value& tensor, const std::vector<int64_t>& coordinates) {
        int64_t offset = tensor.offset;
        for (size_t d = 0; d < coordinates.size(); ++d) {
            if (coordinates[d] < 0 || coordinates[d] >= tensor.shape[d]) throw std::runtime_error("tensor index out of range");
            offset += coordinates[d] * tensor.stride[d];
        }
        if (offset < 0 || uint64_t(offset) >= tensor.storage->numel) throw std::runtime_error("tensor storage offset out of range");
        return offset;
    }

    const CheckpointArchive& archive;
    const Val& state;
};

void writeSafetensors(const std::string& destination, const std::map<std::string, OutputTensor>& outputs) {
    std::string json = "{\"__metadata__\":null";
    uint64_t offset = 0;
    for (const auto& [name, tensor] : outputs) {
        const uint64_t length = tensor.bytes.size();
        json += ",\"" + name + "\":{\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + length) + "],\"dtype\":\"" + tensor.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < tensor.shape.size(); ++d) {
            if (d) json += ",";
            json += std::to_string(tensor.shape[d]);
        }
        json += "]}";
        offset += length;
    }
    json += "}";
    while (json.size() % 8 != 0) json.push_back(' ');
    const std::filesystem::path finalPath(destination);
    if (finalPath.has_parent_path()) std::filesystem::create_directories(finalPath.parent_path());
    const std::string temporary = destination + ".partial";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot create output " + temporary);
        const uint64_t headerLength = json.size();
        out.write(reinterpret_cast<const char*>(&headerLength), 8);
        out.write(json.data(), static_cast<std::streamsize>(json.size()));
        for (const auto& [name, tensor] : outputs)
            out.write(reinterpret_cast<const char*>(tensor.bytes.data()), static_cast<std::streamsize>(tensor.bytes.size()));
        out.flush();
        if (!out.good()) { out.close(); std::error_code ignored; std::filesystem::remove(temporary, ignored); throw std::runtime_error("failed while writing " + destination); }
    }
    std::error_code ec;
    std::filesystem::rename(temporary, finalPath, ec);
    if (ec) { std::filesystem::remove(temporary, ec); throw std::runtime_error("cannot publish converted weights to " + destination); }
}

void usage() {
    std::cerr << "usage: stemline-model-convert --arch htdemucs|scnet|bs-roformer|mdx23c|mel_band_roformer --input CHECKPOINT --output native.safetensors\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string arch, input, output;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") { usage(); return 0; }
            if (i + 1 >= argc) { usage(); return 2; }
            const std::string value = argv[++i];
            if (arg == "--arch") arch = value;
            else if (arg == "--input") input = value;
            else if (arg == "--output") output = value;
            else { usage(); return 2; }
        }
        if (arch == "bs_roformer") arch = "bs-roformer";
        if (arch == "mel-band-roformer" || arch == "melband-roformer" || arch == "melband") arch = "mel_band_roformer";
        if (arch.empty() || input.empty() || output.empty()) { usage(); return 2; }
        if (arch != "htdemucs" && arch != "scnet" && arch != "bs-roformer" && arch != "mdx23c" && arch != "mel_band_roformer")
            throw std::runtime_error("unsupported architecture " + arch);
        std::cout << "PROGRESS 0.02 reading " << arch << " checkpoint\n" << std::flush;
        CheckpointArchive archive(input);
        const auto pickle = archive.entry(archive.picklePath());
        std::cout << "PROGRESS 0.06 parsing " << arch << " tensor index\n" << std::flush;
        PickleReader reader(pickle.bytes, static_cast<size_t>(pickle.size));
        const Val root = reader.read();
        if (!root || root->kind != Value::Kind::Dict) throw std::runtime_error("checkpoint root is not a dictionary");
        Val state = dictGet(root, "state");
        if (!state || state->kind != Value::Kind::Dict) state = root;
        std::vector<Recipe> recipes;
        if (arch == "htdemucs") recipes = recipesForHtDemucs(state);
        else if (arch == "scnet") recipes = recipesForScnet(state);
        else if (arch == "mdx23c") recipes = recipesForMdx23c(state);
        else if (arch == "mel_band_roformer") recipes = recipesForMelBandRoformer(state);
        else recipes = recipesForBsRoformer(state);
        if (arch == "htdemucs" && recipes.size() != 549) throw std::runtime_error("unexpected HTDemucs recipe count " + std::to_string(recipes.size()));
        if (arch == "scnet" && recipes.size() != 348) throw std::runtime_error("unexpected SCNet recipe count " + std::to_string(recipes.size()));
        // BS-RoFormer checkpoints share one tensor layout apart from width,
        // depth and stem-head count. The pinned vocal specialist has 675
        // inference tensors; the four-stem MUSDB model has 1339.
        if (arch == "bs-roformer" && recipes.size() != 675 && recipes.size() != 1339)
            throw std::runtime_error("unexpected BS-RoFormer recipe count " + std::to_string(recipes.size()));
        if (arch == "mdx23c" && recipes.size() != 319)
            throw std::runtime_error("unexpected MDX23C recipe count " + std::to_string(recipes.size()));
        // Both pinned MelBand restoration checkpoints have 684 state tensors:
        // 12 rotary buffers and 672 inference tensors.
        if (arch == "mel_band_roformer" && recipes.size() != 672)
            throw std::runtime_error("unexpected MelBand RoFormer recipe count " + std::to_string(recipes.size()));
        std::cout << "PROGRESS 0.10 preparing " << arch << " weights\n" << std::flush;
        Converter converter(archive, state);
        const auto outputs = converter.build(recipes, arch);
        std::cout << "PROGRESS 0.96 writing native weights\n" << std::flush;
        writeSafetensors(output, outputs);
        uint64_t payload = 0;
        for (const auto& [name, tensor] : outputs) payload += tensor.bytes.size();
        std::cout << "PROGRESS 1.0 done " << arch << "\n";
        std::cout << "COMPLETE {\"arch\":\"" << arch << "\",\"tensors\":" << outputs.size() << ",\"payloadBytes\":" << payload << "}\n" << std::flush;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "stemline-model-convert error: " << e.what() << "\n";
        return 1;
    }
}
