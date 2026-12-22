#include "Engine/Sha256.h"

#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <vector>

namespace stemline
{
namespace
{
    juce::String digestToHex (const unsigned char* digest)
    {
        static constexpr char digits[] = "0123456789abcdef";
        juce::String result;
        result.preallocateBytes (64);
        for (unsigned int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i)
        {
            result += digits[(digest[i] >> 4) & 0xf];
            result += digits[digest[i] & 0xf];
        }
        return result;
    }
}

juce::String sha256OfFile (const juce::File& file)
{
    auto stream = file.createInputStream();
    if (stream == nullptr)
        return {};

    CC_SHA256_CTX context;
    CC_SHA256_Init (&context);
    std::array<unsigned char, 64 * 1024> buffer {};
    while (! stream->isExhausted())
    {
        const auto bytesRead = stream->read (buffer.data(), static_cast<int> (buffer.size()));
        if (bytesRead < 0)
            return {};
        if (bytesRead > 0)
            CC_SHA256_Update (&context, buffer.data(), static_cast<CC_LONG> (bytesRead));
    }

    unsigned char digest[CC_SHA256_DIGEST_LENGTH] {};
    CC_SHA256_Final (digest, &context);
    return digestToHex (digest);
}

juce::String sha256OfBytes (const void* data, size_t size)
{
    CC_SHA256_CTX context;
    CC_SHA256_Init (&context);
    CC_SHA256_Update (&context, data, static_cast<CC_LONG> (size));
    unsigned char digest[CC_SHA256_DIGEST_LENGTH] {};
    CC_SHA256_Final (digest, &context);
    return digestToHex (digest);
}
} // namespace stemline
