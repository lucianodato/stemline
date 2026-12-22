#pragma once

#include <juce_core/juce_core.h>

namespace stemline::json
{
/** JUCE's var::getProperty takes only a name and returns void when absent.
        These helpers preserve an explicit default without repeating isVoid
        checks at every call site.
    */
inline juce::var prop (const juce::var& value, const juce::Identifier& name, const juce::var& fallback = {})
{
    return value.getProperty (name, fallback);
}

inline juce::var prop (const juce::DynamicObject* object, const juce::Identifier& name, const juce::var& fallback = {})
{
    if (object == nullptr)
        return fallback;
    const auto result = object->getProperty (name);
    return result.isVoid() ? fallback : result;
}

inline juce::var prop (const juce::DynamicObject& object, const juce::Identifier& name, const juce::var& fallback = {})
{
    return prop (&object, name, fallback);
}
} // namespace stemline::json
