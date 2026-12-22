#pragma once

#include <juce_core/juce_core.h>

namespace stemline
{
/** Lower-case SHA-256, used to verify model downloads before installation. */
juce::String sha256OfFile (const juce::File& file);
juce::String sha256OfBytes (const void* data, size_t size);
} // namespace stemline
