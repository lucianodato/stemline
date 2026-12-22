#pragma once

#include <juce_core/juce_core.h>

namespace stemline::stemfiles
{
/** Restricts a clip or stem label to characters that are safe in one path
    component, falling back when nothing usable remains.
*/
juce::String safeFileComponent (const juce::String& text, const juce::String& fallback);

/** The display filename shared by Export WAVs and drag-and-drop. */
juce::String stemWavFileName (const juce::String& clipName, const juce::String& stemLabel);

/** Makes a drag-ready entry in dropDirectory for a cached stem. On macOS and
    Linux this is a hard link to the cached WAV, so dragging does not copy or
    re-encode audio. If linking is unavailable it falls back to a file copy.
    The entry is refreshed on every call so ensemble re-blends are reflected.
*/
bool prepareStemDropFile (const juce::File& cachedStemFile,
                          const juce::File& dropDirectory,
                          const juce::String& clipName,
                          const juce::String& stemLabel,
                          juce::File& dropFile,
                          juce::String& error);
}
